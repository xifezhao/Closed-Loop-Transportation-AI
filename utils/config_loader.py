"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Utility Module: Configuration Loader & Deterministic Seeding
-------------------------------------------------------------------------
Provides single-source-of-truth configuration parsing (with zero-dependency
YAML fallback if PyYAML is unavailable) and strict multi-library deterministic
seeding (Python random, NumPy, PyTorch CPU/CUDA, and cuDNN).
"""

import os
import random
import ast
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_scalar(val_str: str) -> Any:
    """Parse scalar or inline list value from a YAML line."""
    val_str = val_str.strip()
    if not val_str:
        return None
    if val_str.lower() in ("true", "yes"):
        return True
    if val_str.lower() in ("false", "no"):
        return False
    if val_str.lower() in ("null", "none", "~"):
        return None
    if (val_str.startswith('"') and val_str.endswith('"')) or (
        val_str.startswith("'") and val_str.endswith("'")
    ):
        return val_str[1:-1]
    if val_str.startswith("[") and val_str.endswith("]"):
        try:
            return ast.literal_eval(val_str)
        except Exception:
            return [
                _parse_scalar(x)
                for x in val_str[1:-1].split(",")
                if x.strip()
            ]
    try:
        if "." in val_str or "e" in val_str.lower():
            return float(val_str)
        return int(val_str)
    except ValueError:
        return val_str


def _strip_inline_comment(line: str) -> str:
    """Strip YAML comments outside of quotes."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _fallback_parse_yaml(text: str) -> Dict[str, Any]:
    """Minimal deterministic parser for 2-level configuration YAML files."""
    root: Dict[str, Any] = {}
    current_section: Optional[str] = None

    for raw_line in text.splitlines():
        clean = _strip_inline_comment(raw_line).rstrip()
        if not clean.strip():
            continue
        indent = len(clean) - len(clean.lstrip(" "))
        stripped = clean.strip()
        if ":" not in stripped:
            continue
        key, raw_val = stripped.split(":", 1)
        key = key.strip()
        raw_val = raw_val.strip()

        if indent == 0:
            if not raw_val:
                root[key] = {}
                current_section = key
            else:
                root[key] = _parse_scalar(raw_val)
                current_section = None
        else:
            if current_section is None:
                root[key] = _parse_scalar(raw_val)
            else:
                if not isinstance(root.get(current_section), dict):
                    root[current_section] = {}
                root[current_section][key] = _parse_scalar(raw_val)

    return root


def load_config(config_name_or_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load experiment configuration from YAML and resolve paths relative to REPO_ROOT.
    """
    if config_name_or_path is None:
        config_name_or_path = os.environ.get("CL_TRANS_CONFIG", "sioux_falls")

    candidate = Path(config_name_or_path)
    if not candidate.suffix:
        candidate = REPO_ROOT / "configs" / f"{config_name_or_path}_config.yaml"
    elif not candidate.is_absolute():
        if (REPO_ROOT / candidate).exists():
            candidate = REPO_ROOT / candidate
        else:
            candidate = REPO_ROOT / "configs" / candidate.name

    if not candidate.exists():
        raise FileNotFoundError(f"Configuration file not found: {candidate}")

    text = candidate.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
        cfg = yaml.safe_load(text)
    except ImportError:
        cfg = _fallback_parse_yaml(text)

    # Normalize data_dir relative to REPO_ROOT
    if "network" in cfg and "data_dir" in cfg["network"]:
        raw_dir = cfg["network"]["data_dir"]
        clean_rel = raw_dir.lstrip("./")
        while clean_rel.startswith("../"):
            clean_rel = clean_rel[3:]
        resolved_dir = (REPO_ROOT / clean_rel).resolve()
        cfg["network"]["resolved_data_dir"] = str(resolved_dir)

    # Validate Theoretical Red Line: lambda >= 1.0
    if "module4_minimax_welfare" in cfg:
        lam = float(cfg["module4_minimax_welfare"].get("lambda_penalty", 1.1))
        if lam < 1.0:
            raise ValueError(
                f"Theoretical Violation in {candidate.name}: lambda_penalty must be >= 1.0, got {lam}"
            )

    return cfg


def set_global_seed(seed: int = 42, deterministic_torch: bool = True) -> None:
    """
    Enforce strict deterministic execution across Python, NumPy, and PyTorch (CPU & CUDA).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if deterministic_torch:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def get_output_dir(subdir: str = "") -> Path:
    """Return (and create) the standardized output directory under REPO_ROOT/outputs."""
    out = REPO_ROOT / "outputs"
    if subdir:
        out = out / subdir
    out.mkdir(parents=True, exist_ok=True)
    return out
