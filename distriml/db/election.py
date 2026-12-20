"""Quién es el coordinador de asignación (CA).

    CA(reachable) = la DB de menor id en `reachable` que consigue lease con quorum(|reachable|) ACKs.

Es determinista dado un `reachable`: todos los nodos con la misma vista calculan el mismo CA. Con |reachable| = 1
la DB es CA de sí misma. Entre vistas distintas (partición) pueden coexistir varios CAs, cada uno con sus
escrituras: es el caso AP y se reconcilia por merge; la consecuencia asumida es trabajo duplicado, no corrupción.

La elección ocurre cuando no hay CA vigente, cuando el CA hizo step down, o cuando un nodo de MENOR id lleva
≥ t_stable continuamente en `reachable` y al día: entonces el CA actual hace handoff (deja de admitir, comprueba
que el candidato tiene el WAL al día, libera sus promesas y hace step down). Nunca se desplaza a un CA con lease
vigente sin handoff: un nodo que va y viene no provoca cambios de coordinador.

Un CA nuevo concede una gracia de t_lease a los attempts vigentes: los workers se re-registran y renuevan.
Los que no, reciben ATTEMPT_REVOKED y su job vuelve a PENDIENTE.
"""
from __future__ import annotations

from distriml.common.config import Config
from distriml.db.lease import LeaseHolder, LeasePromises


class Election:
    def __init__(self, cfg: Config, node_id: str, lease: LeaseHolder, promises: LeasePromises):
        raise NotImplementedError   # TODO(DB-8)

    def ca_of(self, reachable: frozenset[str]) -> str:
        """Candidato a CA de una vista: el menor id."""
        raise NotImplementedError   # TODO(DB-8)

    def tick(self, reachable: frozenset[str]) -> None:
        """Se llama en cada ronda: inicia elección, renueva el lease, hace handoff o step down."""
        raise NotImplementedError   # TODO(DB-8)

    def current_ca(self) -> str | None:
        """El CA de esta vista, o None si no hay uno con lease vigente (las escrituras devuelven 503 no_ca)."""
        raise NotImplementedError   # TODO(DB-8)

    def is_ca(self) -> bool:
        raise NotImplementedError   # TODO(DB-8)

    def on_vote_request(self, term: int, candidate_id: str, candidate_watermark: dict) -> bool:
        """Vota si no votó en ese term, no tiene promesa vigente a otro CA y el candidato está al día."""
        raise NotImplementedError   # TODO(DB-8)
