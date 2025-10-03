# api/Dockerfile
FROM python:3.9-slim

WORKDIR /app
ENV PYTHONPATH=/app:$PYTHONPATH

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# copy only app code; data will be mounted
COPY api /app
COPY src /app/src

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
