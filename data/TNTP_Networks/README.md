# Transportation Networks for Research (TNTP) Datasets

## Provenance & Attribution
The benchmark networks in this directory follow the standardized **Transportation Networks for Research (TNTP)** format curated by the Transportation Networks for Research Core Team (originally maintained by Hillel Bar-Gera and Ben Stabler).

- **Source Reference:** Transportation Networks for Research Core Team, *Transportation Networks for Research*, `https://github.com/bstabler/TransportationNetworks`
- **Primary Literature Citations:**
  - **Sioux Falls Network:** LeBlanc, L. J., Morlok, E. K., & Pierskalla, W. P. (1975). An efficient approach to solving the road network equilibrium traffic assignment problem. *Transportation Research*, 9(5), 309–318.
  - **Chicago Sketch Network:** Boyce, D. E., et al. (1985). *Chicago Area Transportation Study (CATS) Sketch Planning Network*.

## Dataset Summary

| Network | Nodes ($|\mathcal{V}|$) | Directed Links ($|\mathcal{E}|$) | Zones | Active OD Pairs ($|\mathcal{K}|$) | BPR $(\alpha, \beta)$ | Files |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SiouxFalls** | 24 | 76 | 24 | 528 | $(0.15, 4.0)$ | `SiouxFalls/SiouxFalls_net.tntp`<br>`SiouxFalls/SiouxFalls_trips.tntp` |
| **ChicagoSketch** | 933 | 2,950 | 387 | 512 (active corridor subset) | $(0.15, 4.0)$ | `ChicagoSketch/ChicagoSketch_net.tntp`<br>`ChicagoSketch/ChicagoSketch_trips.tntp` |

## File Format Specification

1. **`*_net.tntp` (Physical Link Topology & BPR Parameters):**
   - Header metadata block terminated by `<END OF METADATA>`.
   - Tab-separated link records ending with `;`:
     `init_node`, `term_node`, `capacity` ($C_e$), `length`, `free_flow_time` ($t_{0,e}$), `b` ($\alpha_e$), `power` ($\beta_e$), `speed`, `toll`, `link_type`.
2. **`*_trips.tntp` (Origin-Destination Demand Matrix):**
   - Header metadata block terminated by `<END OF METADATA>`.
   - `Origin <O>` blocks followed by `Destination : Demand;` entries.

## Licensing
The TNTP benchmark datasets are distributed for academic and non-commercial research use under the Open Database License (ODbL) / standard academic benchmark sharing terms.
