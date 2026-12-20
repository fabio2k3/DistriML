"""Cliente HTTP para hablar con otros nodos (lo usan descubrimiento, workers y DBs).

Reglas:
  * Un fallo de red (no conecta, timeout) levanta `TransportError`; un error de contrato del otro nodo
    (400/404/409/503 con cuerpo {"error": ...}) levanta `ContractError`, igual que en el resto del sistema.
  * No reintenta por su cuenta: quien llama decide (cada capa tiene su política de reintentos).
  * Registra cada llamada en el logger `distriml.proxy` (todas las operaciones de red se ven por consola).
"""
from __future__ import annotations


class TransportError(Exception):
    """No se pudo hablar con la dirección (conexión rechazada, timeout, DNS)."""


class PeerClient:
    def __init__(self, timeout_s: float = 5.0):
        # TODO(WD-1): crear el httpx.Client compartido
        raise NotImplementedError

    def post_json(self, address: str, path: str, body: dict, timeout_s: float | None = None) -> dict:
        """POST con cuerpo JSON; devuelve el cuerpo JSON de la respuesta."""
        raise NotImplementedError   # TODO(WD-1)

    def put_bytes(self, address: str, path: str, data: bytes, timeout_s: float | None = None) -> dict:
        raise NotImplementedError   # TODO(WD-1)

    def get_bytes(self, address: str, path: str, timeout_s: float | None = None) -> bytes:
        raise NotImplementedError   # TODO(WD-1)

    def head(self, address: str, path: str, timeout_s: float | None = None) -> bool:
        """True si responde 200."""
        raise NotImplementedError   # TODO(WD-1)

    def close(self) -> None:
        raise NotImplementedError   # TODO(WD-1)
