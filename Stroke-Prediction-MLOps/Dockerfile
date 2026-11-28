
FROM python:3.12-slim

WORKDIR /app

# Copy project files (respects .dockerignore)
COPY . /app

# Install project dependencies
RUN pip install --no-cache-dir -r requirements.txt

# FastAPI port
EXPOSE 8000

# Start FastAPI
CMD ["sh", "-c", "export PYTHONPATH=$PYTHONPATH:/app/scripts:/app/config && uvicorn scripts.inference_api:app --host 0.0.0.0 --port 8000"]
