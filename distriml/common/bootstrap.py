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

import json
import os
import signal
import socket
import tempfile
import threading
import uuid
from distriml.common.log import get_logger
import uvicorn

_log = get_logger("bootstrap")


def _save_identity(path: Path, data: dict) -> None:
    """Escritura atómica: temporal, fsync y rename."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load_identity(cfg: Config, role: Role) -> NodeInfo:
    """Identidad persistida del nodo. Si `cfg.node_id` está vacío levanta un error de configuración: el nodo no arranca."""
    if not cfg.node_id:
        raise ValueError("falta DISTRIML_NODE_ID: cada nodo necesita un identificador único")
    path = cfg.data_dir / "node.json"
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        node_id, incarnation = saved["node_id"], saved["incarnation"]
    except (OSError, ValueError, KeyError, TypeError):      
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        node_id, incarnation = cfg.node_id, str(uuid.uuid4())
        _save_identity(path, {"node_id": node_id, "incarnation": incarnation})
    if node_id != cfg.node_id:
        raise ValueError(f"{path} es del nodo {node_id!r}, no de {cfg.node_id!r}: revisa el volumen de datos")
    address = cfg.advertise_address or f"{socket.gethostname()}:{cfg.api_port}"
    return NodeInfo(cfg.node_id, role, cfg.cluster_id, incarnation, address)


def serve(app, cfg: Config) -> None:
    """Sirve `app` (FastAPI) hasta que el proceso se detenga."""
    uvicorn.run(app, host=cfg.api_host, port=cfg.api_port, log_level="warning")


def run_until_signal(on_stop: Callable[[], None]) -> None:
    """Bloquea hasta SIGTERM/SIGINT y llama a `on_stop` una vez."""
    stop = threading.Event()

    def handler(signum, frame):
        _log.info("señal %s recibida: parando", signal.Signals(signum).name)
        stop.set()

    previous = {s: signal.signal(s, handler) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        while not stop.wait(0.5):       
            pass
        on_stop()
    finally:
        for signum, old in previous.items():
            signal.signal(signum, old)
