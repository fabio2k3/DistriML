"""Camino de escritura.

Contrato:  200 OK  ⇔  el CA tiene lease vigente y quorum(|R0|) nodos de R0 (incluido el CA) han escrito la entrada
con fsync y la han confirmado, con R0 = reachable(CA) fijado en la admisión. R0 no cambia durante la vida de la
entrada. Con |R0| = 1 basta la copia local.

Flujo (cliente -> cualquier DB):
  1. Idempotencia: la identidad de la entidad se deriva de (client_id, client_request_id); si ya existe se devuelve
     su resultado. Mismo id con contenido distinto => 409.
  2. La DB que recibe calcula el CA de su vista: sin CA => 503 no_ca; si el CA es otro, reenvía internamente
     (el cliente nunca recibe redirecciones).
  3. El CA fija R0, asigna entry_id (++counter), vc y term, escribe en su WAL con fsync y manda WALAppend a R0.
  4. Cada nodo de R0 rechaza si tiene promesa a otro CA; si no, escribe con fsync y confirma.
  5. Con quorum(|R0|) confirmaciones y lease vigente => CONFIRMED y 200. Si no llegan en t_confirm => 503 no_confirm:
     la entrada sigue viva y converge por sync (el cliente debe reconciliar por client_request_id; un 503 no
     significa ausencia).
Nunca hay un "aceptado provisional": o 200 o 503.
"""
from __future__ import annotations

from distriml.db.wal import WALEntry


class WritePath:
    def __init__(self, node):
        """`node`: el DBNode (da acceso a WAL, estado, election, reachability y al transporte)."""
        raise NotImplementedError   # TODO(DB-5)

    def submit(self, op: str, payload: dict, *, key: str) -> dict:
        """Admite una operación de cliente. `key` es el id derivado que la hace idempotente.
        Devuelve {"entry_id": ...} o levanta ContractError (409 / 503 no_ca / 503 no_confirm)."""
        raise NotImplementedError   # TODO(DB-5)

    def as_ca(self, op: str, payload: dict, *, key: str) -> WALEntry:
        """Parte del CA: admisión, WALAppend a R0 y espera de la mayoría."""
        raise NotImplementedError   # TODO(DB-5)

    def on_wal_append(self, entry: WALEntry, r0: list[str]) -> bool:
        """Parte de un nodo de R0: rechaza si hay promesa vigente a otro CA; si no, escribe y confirma."""
        raise NotImplementedError   # TODO(DB-5)
