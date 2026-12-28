"""Proceso de un nodo worker: `python -m distriml.worker.main`.

Es el punto de entrada de la imagen del worker: no importa nada de `db` ni de `client`.
Arranca, en este orden: configuración (variables DISTRIML_*), logging, identidad del nodo
(`common/bootstrap.load_identity`), descubrimiento, servidor HTTP mínimo (solo para responder a /node/hello), el
cliente `RemoteDB` y el `Worker`. Se detiene de forma ordenada con SIGTERM: llama a `Worker.stop()`, que aborta el
attempt en curso para que otro lo retome desde el último checkpoint confirmado.

Añadir un proceso de estos añade un worker; detenerlo lo retira. No hay un número fijo.
"""
from __future__ import annotations

import os
import threading

from distriml.common.bootstrap import load_identity, run_until_signal, serve
from distriml.common.config import load_config
from distriml.common.log import get_logger, setup_logging
from distriml.common.messages import Role
from distriml.common.transport import PeerClient
from distriml.discovery.discovery import Discovery
from distriml.discovery.router import node_app
from distriml.worker.remote_db import RemoteDB
from distriml.worker.worker import Worker


def main() -> None:
    cfg = load_config()
    setup_logging(cfg.log_level)
    log = get_logger(f"worker.{cfg.node_id}")
    me = load_identity(cfg, Role.WORKER)

    transport = PeerClient()
    discovery = Discovery(cfg, me, transport=transport)
    app = node_app(discovery)

    def server() -> None:
        try:
            serve(app, cfg)
        except BaseException:           
            log.exception("falló el servidor HTTP")
        log.error("el servidor HTTP se ha parado: termino el proceso")
        os._exit(1)                 

    threading.Thread(target=server, name="http", daemon=True).start()
    discovery.start()
    worker = Worker(me.node_id, RemoteDB(cfg, discovery, transport), cfg, autostart=False)
    worker.start()
    log.info("escuchando en %s:%d (anunciado como %s)", cfg.api_host, cfg.api_port, me.address)

    def stop() -> None:
        worker.stop()
        discovery.stop()

    run_until_signal(stop)


if __name__ == "__main__":
    main()