FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements/runtime.txt .
RUN pip install --no-cache-dir -r runtime.txt
COPY vehicle_failure/ ./vehicle_failure/
COPY scripts/sagemaker_entrypoint.py ./ml.py
ENTRYPOINT ["python", "/app/ml.py"]
