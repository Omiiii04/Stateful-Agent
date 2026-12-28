FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libpq-dev tesseract-ocr tesseract-ocr-eng && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml ./
COPY src ./src
COPY infra ./infra
RUN pip install --no-cache-dir .
EXPOSE 8000
CMD ["uvicorn","stateful_agent.api:app","--host","0.0.0.0","--port","8000"]
