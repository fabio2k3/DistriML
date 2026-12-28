"""Cliente HTTP para hablar con otros nodos (lo usan descubrimiento, workers y DBs).

Reglas:
  * Un fallo de red (no conecta, timeout) levanta `TransportError`; un error de contrato del otro nodo
    (400/404/409/503 con cuerpo {"error": ...}) levanta `ContractError`, igual que en el resto del sistema.
  * No reintenta por su cuenta: quien llama decide (cada capa tiene su política de reintentos).
  * Registra cada llamada en el logger `distriml.proxy` (todas las operaciones de red se ven por consola).
"""
from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request

from distriml.common.errors import ContractError
from distriml.common.log import get_logger

_CONTRACT_STATUS = (400, 404, 409, 503)

class TransportError(Exception):
    """No se pudo hablar con la dirección (conexión rechazada, timeout, DNS)."""

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def _contract_error(status: int, body: bytes) -> ContractError | None:
    """Reconstruye el ContractError del cuerpo {"error": ...}; None si la respuesta no es del contrato."""
    if status not in _CONTRACT_STATUS:
        return None
    try:
        err = json.loads(body)["error"]
        return ContractError(status, err["reason"], err.get("message", ""), err.get("retry_after"))
    except (ValueError, KeyError, TypeError, AttributeError):
        return None

class PeerClient:
    def __init__(self, timeout_s: float = 5.0):
        self.timeout_s = timeout_s
        self.log = get_logger("proxy")
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def _request(self, method: str, address: str, path: str, data: bytes | None = None,
                 content_type: str | None = None, timeout_s: float | None = None) -> tuple[int, bytes]:
        """Hace una petición y devuelve (status, cuerpo), también cuando el status es de error."""
        headers = {"Content-Type": content_type} if content_type else {}
        request = urllib.request.Request(f"http://{address}{path}", data=data, headers=headers, method=method)
        timeout = self.timeout_s if timeout_s is None else timeout_s
        try:
            try:
                with self._opener.open(request, timeout=timeout) as response:
                    status, body = response.status, response.read()
            except urllib.error.HTTPError as exc:       # el nodo contestó, pero con un status de error
                with exc:
                    status, body = exc.code, exc.read()
        except (OSError, http.client.HTTPException) as exc:
            self.log.warning("%s %s%s -> sin respuesta (%s)", method, address, path, exc)
            raise TransportError(f"{method} {address}{path}: {exc}") from exc
        self.log.debug("%s %s%s -> %d", method, address, path, status)
        return status, body

    def _checked(self, method: str, address: str, path: str, **kwargs) -> bytes:
        """Devuelve el cuerpo de una respuesta 200; en otro caso levanta el error que corresponda."""
        status, body = self._request(method, address, path, **kwargs)
        if status == 200:
            return body
        raise _contract_error(status, body) or TransportError(f"{method} {address}{path}: status {status}")

    @staticmethod
    def _decode(body: bytes, address: str, path: str):
        try:
            return json.loads(body)
        except ValueError as exc:
            raise TransportError(f"{address}{path}: la respuesta no es JSON") from exc

    def post_json(self, address: str, path: str, body: dict, timeout_s: float | None = None) -> dict:
        """POST con cuerpo JSON; devuelve el cuerpo JSON de la respuesta."""
        reply = self._checked("POST", address, path, data=json.dumps(body).encode(),
                              content_type="application/json", timeout_s=timeout_s)
        return self._decode(reply, address, path)

    def put_bytes(self, address: str, path: str, data: bytes, timeout_s: float | None = None) -> dict:
        reply = self._checked("PUT", address, path, data=data,
                              content_type="application/octet-stream", timeout_s=timeout_s)
        return self._decode(reply, address, path)

    def get_bytes(self, address: str, path: str, timeout_s: float | None = None) -> bytes:
        return self._checked("GET", address, path, timeout_s=timeout_s)

    def head(self, address: str, path: str, timeout_s: float | None = None) -> bool:
        """True si responde 200."""
        status, _ = self._request("HEAD", address, path, timeout_s=timeout_s)
        return status == 200

    def close(self) -> None:
        """urllib abre una conexión por petición, así que no queda nada abierto."""
