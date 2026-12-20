"""Mensajes entre DBs (cuerpos de las rutas /peer/*).

Solo los usan las DBs; los workers y el descubrimiento no los ven.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Digest:
    node_id: str
    incarnation: str
    term: int
    root_hash: str              # hex de 256 bits
    ca_address: str | None
    stats_delta: dict = field(default_factory=dict)


@dataclass
class Summary:
    watermark: dict             # {"leader_id/incarnation": mayor counter contiguo}
    gaps: dict                  # {"leader_id/incarnation": [counters presentes por encima del watermark]}


@dataclass
class PushPull:
    entries: list[dict]


@dataclass
class WALAppend:
    entry: dict
    r0: list[str]               # snapshot de reachable(CA) al admitir la entrada


@dataclass
class LeaseRequest:
    ca_id: str
    term: int
    lease_ms: int               # duración, no instante absoluto


@dataclass
class VoteRequest:
    term: int
    candidate_id: str
    watermark: dict
