FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY runtime.txt .
RUN pip install --no-cache-dir -r runtime.txt
COPY ml.py api.py features.json ./
ENTRYPOINT ["python", "/app/ml.py"]
