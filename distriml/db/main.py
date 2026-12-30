"""Proceso de un nodo DB: `python -m distriml.db.main`.

Orden de arranque: configuración (DISTRIML_*), logging, identidad del nodo (`common/bootstrap.load_identity`),
descubrimiento, DBNode, servidor HTTP (`common/bootstrap.serve`). Se detiene de forma ordenada con SIGTERM.
Es el punto de entrada de la imagen de la DB: no importa nada de `worker` ni de `client`.

Añadir un proceso de estos añade una DB; no hay un número fijo.
"""
from __future__ import annotations

import os
import threading

from distriml.common.bootstrap import load_identity, run_until_signal, serve
from distriml.common.config import load_config
from distriml.common.log import get_logger, setup_logging
from distriml.common.messages import Role
from distriml.common.transport import PeerClient
from distriml.db.node import DBNode
from distriml.db.peer_api import create_db_app
from distriml.discovery.discovery import Discovery
from distriml.db.inference import InferenceService      


def main() -> None:
    cfg = load_config()
    setup_logging(cfg.log_level)
    log = get_logger(f"db.{cfg.node_id}")
    me = load_identity(cfg, Role.DB)

    discovery = Discovery(cfg, me, transport=PeerClient())
    node = DBNode(cfg, discovery)            # carga el WAL y reconstruye el estado antes de aceptar tráfico
    node.inference = InferenceService(node)  # ← nueva
    app = create_db_app(node)

    def server() -> None:
        try:
            serve(app, cfg)
        except BaseException:
            log.exception("falló el servidor HTTP")
        log.error("el servidor HTTP se ha parado: termino el proceso")
        os._exit(1)

    threading.Thread(target=server, name="http", daemon=True).start()
    discovery.start()
    node.start()
    log.info("escuchando en %s:%d (anunciado como %s)", cfg.api_host, cfg.api_port, me.address)

    def stop() -> None:
        node.stop()
        discovery.stop()

    run_until_signal(stop)


if __name__ == "__main__":
    main()
