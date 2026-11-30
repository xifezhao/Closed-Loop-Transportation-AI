FROM python:3.11-slim

WORKDIR /workspace/Closed-Loop-Transportation-AI

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run unit tests and reproduce all experiments & figures by default
CMD ["sh", "-c", "python3 -m unittest discover -s tests -v && python3 main.py --exp all --plot"]
