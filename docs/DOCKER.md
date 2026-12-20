# Red de contenedores

Una imagen por tipo de nodo, cada una con solo las librerías que necesita (`requirements/<tipo>.txt`):

| Imagen | Nodo | Punto de entrada | Librerías |
|---|---|---|---|
| `distriml-db` | base de datos | `python -m distriml.db.main` | numpy, scikit-learn, fastapi, uvicorn, httpx |
| `distriml-worker` | worker | `python -m distriml.worker.main` | numpy, scikit-learn, fastapi, uvicorn, httpx |
| `distriml-client` | consola del usuario | `python -m distriml.client` | httpx |

Cada nodo guarda su disco en `/data` (el cliente, su identidad en `/home/user/.distriml`); montar un volumen con nombre
conserva el estado entre reinicios, y quitarlo equivale a un nodo que vuelve con el disco vacío.

> Estos comandos están sin probar: el entorno donde se escribieron no tiene demonio de Docker, y los puntos de entrada
> de `db` y `worker` aún son esqueleto. Probarlos es parte del Hito 1.

## Construir las imágenes

Desde la raíz del repositorio:

```bash
docker build -f docker/db.Dockerfile     -t distriml-db .
docker build -f docker/worker.Dockerfile -t distriml-worker .
docker build -f docker/client.Dockerfile -t distriml-client .
```

## Red y nodos

Una red definida por el usuario da DNS entre contenedores. Todas las DBs comparten el alias `distriml-db`, que es el
nombre DNS que usan los demás nodos para descubrirlas.

```bash
docker network create distriml-net

# Una DB (repetir con db2, db3, ... para añadir más)
docker run -d --name db1 --network distriml-net --network-alias distriml-db \
  -e DISTRIML_NODE_ID=db1 -e DISTRIML_ADVERTISE=db1:8080 -e DISTRIML_DNS_NAME=distriml-db \
  -v db1-data:/data distriml-db

# Un worker (repetir con w2, w3, ...)
docker run -d --name w1 --network distriml-net \
  -e DISTRIML_NODE_ID=w1 -e DISTRIML_ADVERTISE=w1:8080 -e DISTRIML_DNS_NAME=distriml-db \
  -v w1-data:/data distriml-worker

# Consola del usuario
docker run -it --rm --network distriml-net \
  -e DISTRIML_URL=http://distriml-db:8080 \
  -v client-data:/home/user/.distriml distriml-client
```

## Fallos de prueba

```bash
docker stop db1 && docker start db1          # una DB cae y vuelve con su disco
docker rm -f db1 && docker volume rm db1-data  # vuelve con el disco vacío (nueva incarnation)
docker network disconnect distriml-net db2   # parte la red
docker network connect --alias distriml-db distriml-net db2
```
