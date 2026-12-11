
FROM python:3.11-slim

WORKDIR /app

# Installer les dépendances
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code du modèle
COPY main.py .
COPY uq_common.py .
COPY src/ ./src/

# Dossier des résultats
RUN mkdir -p /app/outputs

# Commande de lancement
ENTRYPOINT ["python", "main.py"]

CMD ["--data-dir", "/app/data", "--output-dir", "/app/outputs", "--seeds", "0", "1", "2", "3"]
