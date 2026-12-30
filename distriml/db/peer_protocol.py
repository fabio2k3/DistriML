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
class DigestReply:
    """Respuesta a un Digest: `result` es "ack" (mismo conjunto de entradas) o "need" (difieren). Lleva la
    identidad de quien responde para que el emisor también registre que lo vio."""
    result: str
    node_id: str
    incarnation: str
    term: int
    root_hash: str
    ca_address: str | None
    stats_delta: dict = field(default_factory=dict)


@dataclass
class Summary:
    watermark: dict             # {"leader_id/incarnation": mayor counter contiguo}
    gaps: dict                  # {"leader_id/incarnation": [counters presentes por encima del watermark]}


@dataclass
class PushPull:
    """Un lote de entradas y el summary de quien las envía; la respuesta (PushPullReply) trae, a su vez, las
    entradas que el emisor no tiene según ese summary."""
    entries: list[dict]
    summary: dict | None = None


@dataclass
class PushPullReply:
    entries: list[dict]
    more: bool = False          # quedan entradas por mandar al emisor (no cupieron en este lote)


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
