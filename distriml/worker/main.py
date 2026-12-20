"""Proceso de un nodo worker: `python -m distriml.worker.main`.

Es el punto de entrada de la imagen del worker: no importa nada de `db` ni de `client`.
Arranca, en este orden: configuración (variables DISTRIML_*), logging, identidad del nodo
(`common/bootstrap.load_identity`), descubrimiento, servidor HTTP mínimo (solo para responder a /node/hello), el
cliente `RemoteDB` y el `Worker`. Se detiene de forma ordenada con SIGTERM: llama a `Worker.stop()`, que aborta el
attempt en curso para que otro lo retome desde el último checkpoint confirmado.

Añadir un proceso de estos añade un worker; detenerlo lo retira. No hay un número fijo.
"""
from __future__ import annotations


def main() -> None:
    raise NotImplementedError   # TODO(WD-6)


if __name__ == "__main__":
    main()
