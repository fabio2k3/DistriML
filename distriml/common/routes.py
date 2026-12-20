"""Rutas HTTP entre nodos: el contrato de red entre DBs, workers y descubrimiento.

Cada ruta dice quién la sirve y quién la llama. Cuerpos y respuestas son JSON salvo los artefactos
(bytes). Los errores usan el mismo formato que la API del cliente (`ContractError.to_body()`).
Cambiar una ruta o su cuerpo exige acuerdo entre quienes desarrollan la DB y los workers.

Hacia cualquier nodo (sirve descubrimiento; lo llama cualquier nodo)
    POST /node/hello            Hello       -> HelloReply

Worker -> cualquier DB (la DB que lo recibe reenvía internamente al coordinador; el worker no sigue redirecciones)
    POST /worker/register       {"worker_id"}                                         -> WorkerConfig
    POST /worker/request-job    {"worker_id"}                                         -> Assignment | null
    POST /worker/renew          {"worker_id","attempt_id"}                            -> {"result": RENEW_*}
    POST /worker/checkpoint     {"worker_id","attempt_id","batch_idx","sha256","metrics"} -> {"result": CKPT_*}
    POST /worker/complete       {"worker_id","attempt_id","model_sha256","metrics"}   -> {"result": COMPLETE_*}
    POST /worker/failure        {"worker_id","attempt_id","error"}                    -> {}
    POST /worker/unavailable    {"worker_id","attempt_id","sha256"}                   -> {}

Artefactos (worker -> cualquier DB; DB -> DB para replicar)
    PUT  /artifacts/{sha256}    bytes                                                 -> {"stored": bool}
    GET  /artifacts/{sha256}                                                          -> bytes | 503 artifact_unavailable
    HEAD /artifacts/{sha256}                                                          -> 200 | 404

DB -> DB (solo las sirven y llaman DBs; el contenido está en db/peer_protocol.py)
    POST /peer/digest  /peer/summary  /peer/pushpull  /peer/wal-append
    POST /peer/lease   /peer/vote     /peer/forward
"""
from __future__ import annotations

NODE_HELLO = "/node/hello"

WORKER_REGISTER = "/worker/register"
WORKER_REQUEST_JOB = "/worker/request-job"
WORKER_RENEW = "/worker/renew"
WORKER_CHECKPOINT = "/worker/checkpoint"
WORKER_COMPLETE = "/worker/complete"
WORKER_FAILURE = "/worker/failure"
WORKER_UNAVAILABLE = "/worker/unavailable"

ARTIFACT = "/artifacts/{sha256}"

PEER_DIGEST = "/peer/digest"
PEER_SUMMARY = "/peer/summary"
PEER_PUSHPULL = "/peer/pushpull"
PEER_WAL_APPEND = "/peer/wal-append"
PEER_LEASE = "/peer/lease"
PEER_VOTE = "/peer/vote"
PEER_FORWARD = "/peer/forward"
