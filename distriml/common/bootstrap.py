"""Arranque común de un proceso de nodo (lo usan `db/main.py` y `worker/main.py`).

Cada tipo de nodo corre como un proceso independiente dentro de su propio contenedor; este módulo concentra lo que
los procesos de nodo comparten para que sus `main.py` queden en pocas líneas:

  * `load_identity`   lee o crea `node.json` en `data_dir`. El node_id viene siempre de la configuración
                      (`DISTRIML_NODE_ID`) y es obligatorio. La incarnation es un UUID nuevo cada vez que el nodo
                      arranca con el disco vacío; con el disco intacto se conserva.
  * `serve`           arranca el servidor HTTP del nodo (uvicorn) en `api_host:api_port`.
  * `run_until_signal` espera SIGTERM / SIGINT y ejecuta una función de parada ordenada.

No conoce a la DB ni al worker: recibe lo que debe arrancar y parar.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from distriml.common.config import Config
from distriml.common.messages import NodeInfo, Role


def load_identity(cfg: Config, role: Role) -> NodeInfo:
    """Identidad persistida del nodo. Si `cfg.node_id` está vacío levanta un error de configuración: el nodo no arranca."""
    raise NotImplementedError   # TODO(WD-8)


def serve(app, cfg: Config) -> None:
    """Sirve `app` (FastAPI) hasta que el proceso se detenga."""
    raise NotImplementedError   # TODO(WD-8)


def run_until_signal(on_stop: Callable[[], None]) -> None:
    """Bloquea hasta SIGTERM/SIGINT y llama a `on_stop` una vez."""
    raise NotImplementedError   # TODO(WD-8)
