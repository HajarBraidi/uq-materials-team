FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY uq_common.py .
COPY src/ ./src/
COPY config/ ./config/

RUN mkdir -p /app/outputs

ENTRYPOINT ["python", "main.py"]

CMD ["--data-dir", "/app/data", "--output-dir", "/app/outputs", "--seeds", "0", "1", "2", "3"]
