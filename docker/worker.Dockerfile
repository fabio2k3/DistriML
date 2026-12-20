# Imagen del nodo worker. Construir desde la raíz del repositorio:
#   docker build -f docker/worker.Dockerfile -t distriml-worker .
FROM python:3.13-slim
WORKDIR /app
COPY requirements/worker.txt requirements/worker.txt
RUN pip install --no-cache-dir -r requirements/worker.txt
COPY distriml/__init__.py distriml/__init__.py
COPY distriml/common distriml/common
COPY distriml/discovery distriml/discovery
COPY distriml/worker distriml/worker
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app DISTRIML_DATA_DIR=/data
VOLUME /data
EXPOSE 8080
CMD ["python", "-m", "distriml.worker.main"]
