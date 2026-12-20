"""Proceso de un nodo DB: `python -m distriml.db.main`.

Orden de arranque: configuración (DISTRIML_*), logging, identidad del nodo (`common/bootstrap.load_identity`),
descubrimiento, DBNode, servidor HTTP (`common/bootstrap.serve`). Se detiene de forma ordenada con SIGTERM.
Es el punto de entrada de la imagen de la DB: no importa nada de `worker` ni de `client`.

Añadir un proceso de estos añade una DB; no hay un número fijo.
"""
from __future__ import annotations


def main() -> None:
    raise NotImplementedError   # TODO(DB-14)


if __name__ == "__main__":
    main()
