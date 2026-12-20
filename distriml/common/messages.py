"""Mensajes compartidos entre descubrimiento y el resto de nodos.

Es el contrato más pequeño entre las DBs y el resto de nodos (descubrimiento y workers): ambos lados importan
estos tipos y ninguno los cambia sin acordarlo con el otro.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum


class Role(str, Enum):
    DB = "db"
    WORKER = "worker"


@dataclass(frozen=True)
class NodeInfo:
    """Quién es un nodo. La identidad es `node_id`, nunca la dirección."""
    node_id: str
    role: Role
    cluster_id: str
    incarnation: str            # UUID nuevo cada vez que el nodo arranca con disco vacío
    address: str                # host:puerto con el que se le llega

    def to_dict(self) -> dict:
        d = asdict(self)
        d["role"] = self.role.value
        return d

    @staticmethod
    def from_dict(d: dict) -> "NodeInfo":
        return NodeInfo(node_id=d["node_id"], role=Role(d["role"]), cluster_id=d["cluster_id"],
                        incarnation=d["incarnation"], address=d["address"])


@dataclass(frozen=True)
class Hello:
    """Saludo que se envía a una dirección candidata. Sin cifrado ni autenticación (red de confianza)."""
    sender: NodeInfo

    def to_dict(self) -> dict:
        return {"sender": self.sender.to_dict()}

    @staticmethod
    def from_dict(d: dict) -> "Hello":
        return Hello(sender=NodeInfo.from_dict(d["sender"]))


@dataclass(frozen=True)
class HelloReply:
    """Respuesta al saludo: quién es el nodo que contesta."""
    responder: NodeInfo

    def to_dict(self) -> dict:
        return {"responder": self.responder.to_dict()}

    @staticmethod
    def from_dict(d: dict) -> "HelloReply":
        return HelloReply(responder=NodeInfo.from_dict(d["responder"]))
