# Imagen del nodo db. Construir desde la raíz del repositorio:
#   docker build -f docker/db.Dockerfile -t distriml-db .
FROM python:3.13-slim
WORKDIR /app
COPY requirements/db.txt requirements/db.txt
RUN pip install --no-cache-dir -r requirements/db.txt
COPY distriml/__init__.py distriml/__init__.py
COPY distriml/common distriml/common
COPY distriml/discovery distriml/discovery
COPY distriml/storage distriml/storage
COPY distriml/api distriml/api
COPY distriml/db distriml/db
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app DISTRIML_DATA_DIR=/data
VOLUME /data
EXPOSE 8080
CMD ["python", "-m", "distriml.db.main"]
