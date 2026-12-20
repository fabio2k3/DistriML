"""Lease del coordinador de asignación (CA) y promesas de los demás nodos.

El CA renueva su lease cada t_lease/3:
  1. Envía la petición a todas las `reachable` y anota el instante de envío (reloj local).
  2. Cada nodo que la acepta PROMETE no conceder lease a otro CA ni aceptar WALAppend de otro CA durante t_lease
     (medido en su reloj local).
  3. Con ≥ quorum(|reachable|) ACKs: lease_until = t_envío + t_lease − ε y sigue siendo CA.
  4. Si no: step down: deja de actuar como CA y de admitir escrituras.

No hay relojes sincronizados: cada nodo mide en su reloj monótono local y se asume solo una deriva acotada (ε). Los
plazos viajan como duraciones. El `term` no depende del tiempo.
"""
from __future__ import annotations

from distriml.common.config import Config


class LeaseHolder:
    """Lado del CA: pide y conserva su lease."""

    def __init__(self, cfg: Config, node_id: str, clock=None):
        raise NotImplementedError   # TODO(DB-7)

    def renew(self, reachable: frozenset[str]) -> bool:
        """Intenta renovar con la mayoría de `reachable`; True si sigue siendo CA."""
        raise NotImplementedError   # TODO(DB-7)

    def valid(self) -> bool:
        """True mientras lease_until (con ε descontado) no haya expirado."""
        raise NotImplementedError   # TODO(DB-7)

    def step_down(self) -> None:
        raise NotImplementedError   # TODO(DB-7)


class LeasePromises:
    """Lado de cada nodo: a qué CA ha prometido y hasta cuándo."""

    def __init__(self, cfg: Config, clock=None):
        raise NotImplementedError   # TODO(DB-7)

    def grant(self, candidate_id: str, term: int) -> bool:
        """Concede (y registra) la promesa si no hay otra vigente a un CA distinto."""
        raise NotImplementedError   # TODO(DB-7)

    def accepts_from(self, ca_id: str, term: int) -> bool:
        """¿Acepta WALAppend de este CA? No si tiene una promesa vigente a otro, o si el term es menor."""
        raise NotImplementedError   # TODO(DB-7)
