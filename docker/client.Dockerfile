# Imagen del cliente (consola). Construir desde la raíz del repositorio:
#   docker build -f docker/client.Dockerfile -t distriml-client .
FROM python:3.13-slim
WORKDIR /app
COPY requirements/client.txt requirements/client.txt
RUN pip install --no-cache-dir -r requirements/client.txt
COPY distriml/__init__.py distriml/__init__.py
COPY distriml/common distriml/common
COPY distriml/client distriml/client
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app DISTRIML_HOME=/home/user/.distriml
VOLUME /home/user/.distriml
ENTRYPOINT ["python", "-m", "distriml.client"]
