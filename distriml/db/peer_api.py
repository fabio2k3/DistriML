"""Rutas HTTP de la DB: cliente, worker, artefactos y /peer/*.

Construye la aplicación FastAPI de un nodo DB juntando:
  * la API del cliente (`distriml/api/app.py`, ya hecha; recibe el `DBNode` como `DBService`);
  * las rutas de worker (`common/routes.py`: /worker/*), que llaman a los métodos de worker del `DBNode`;
  * el router de artefactos de `storage/artifact_router.py`;
  * la ruta /node/hello de `Discovery.handle_hello`;
  * las rutas /peer/* de sync, WALAppend, lease, voto y reenvío al CA.
"""
from __future__ import annotations

from distriml.db.node import DBNode


def create_db_app(node: DBNode):
    raise NotImplementedError   # TODO(DB-14)
