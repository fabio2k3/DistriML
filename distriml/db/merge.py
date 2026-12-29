"""Reglas de reconciliación por dominio.

Todas son funciones puras del conjunto de entradas de una clave, conmutativas, asociativas e idempotentes
(o equivalentes a ello): por eso el orden de llegada no cambia el resultado.

    Altas (datasets, jobs, modelos)   unión por id derivado; mismo id con contenido distinto => prevalece la de
                                      menor (peso, entry_id) y la otra queda marcada como conflictiva, sin efectos
    Estado terminal de un job         máximo: CANCELADO < FALLIDO < COMPLETADO
                                      (un modelo entrenado nunca se pierde por una cancelación concurrente)
    last_confirmed_batch              progreso de la cadena del attempt ganador
    Membership                        máximo monótono por (node_id, incarnation): JOINING < ACTIVE < LEAVING < REMOVED
    Entrenamiento                     attempt ganador (ver `rank_attempts`); nunca se mezclan cadenas distintas
    Versiones de un modelo            canónica = la del attempt mejor clasificado; el resto, ORPHANED

Formas de los datos que reciben estas funciones (diccionarios simples, sin depender de `WALEntry`):

    attempt   {"attempt_id": str, "base_attempt": str | None, "base_batch": int, "revoked": bool,
               "batches": {batch_idx: peso}}
              `batches` solo contiene los batches VÁLIDOS del attempt (ver state.py) y `peso` es la suma de las
              componentes del `vc` de su entrada, el desempate que respeta la causalidad.
    version   {"version_id": str, "attempt_id": str, "deleted": bool, ...}   (se conservan los demás campos)
    nodo      {"incarnation": str, "status": str, "address": str | None, "tie": (peso, entry_id)}
"""
from __future__ import annotations

from typing import Iterable

from distriml.common import constants as C

# Orden de los estados terminales de un job: gana el mayor.
TERMINAL_ORDER = (C.CANCELADO, C.FALLIDO, C.COMPLETADO)

# Orden de los estados persistentes de un nodo: gana el mayor.
JOINING, ACTIVE, LEAVING, REMOVED = "JOINING", "ACTIVE", "LEAVING", "REMOVED"
MEMBERSHIP_ORDER = (JOINING, ACTIVE, LEAVING, REMOVED)

Batch = tuple[str, int]             # (attempt_id dueño del batch, batch_idx)


# ---------------------------------------------------------------------------------------------- cadenas
def chain_of(attempt_id: str, attempts_by_id: dict[str, dict]) -> list[Batch] | None:
    """Cadena de checkpoints del attempt: los batches de su `base` hasta `base_batch`, seguidos de los suyos
    contiguos desde `base_batch + 1`. El elemento i de la lista es el batch i + 1.

    Devuelve None si la información está incompleta: el attempt no se conoce, su `base` aún no ha llegado, la
    cadena de la base es más corta que `base_batch` (le faltan batches por llegar) o la base forma un ciclo.
    Un attempt con cadena incompleta no puede ganar todavía."""
    return _chain(attempt_id, attempts_by_id, frozenset())


def _chain(attempt_id: str, by_id: dict[str, dict], visiting: frozenset[str]) -> list[Batch] | None:
    attempt = by_id.get(attempt_id)
    if attempt is None or attempt_id in visiting:
        return None
    base_id, base_k = attempt.get("base_attempt"), attempt.get("base_batch", 0)
    if base_id is None:
        if base_k:
            return None                                  # parte "de una base" que no dice cuál es
        chain: list[Batch] = []
    else:
        base_chain = _chain(base_id, by_id, visiting | {attempt_id})
        if base_chain is None or len(base_chain) < base_k:
            return None
        chain = list(base_chain[:base_k])
    k = base_k + 1
    while k in attempt["batches"]:
        chain.append((attempt_id, k))
        k += 1
    return chain


def chain_progress(attempt_id: str, attempts_by_id: dict[str, dict]) -> int:
    """Longitud de la cadena del attempt, o -1 si su información está incompleta (ver `chain_of`)."""
    chain = chain_of(attempt_id, attempts_by_id)
    return -1 if chain is None else len(chain)


def _rank_key(attempt: dict, chain: list[Batch], by_id: dict[str, dict]) -> tuple:
    last_weight = by_id[chain[-1][0]]["batches"][chain[-1][1]] if chain else 0
    return len(chain), not attempt["revoked"], last_weight, attempt["attempt_id"]


def rank_attempts(attempts: Iterable[dict]) -> list[str]:
    """Los attempts con información completa, del mejor al peor. Orden total (función pura del conjunto):
      1. mayor progreso de su cadena de checkpoints;
      2. un attempt no revocado gana a uno revocado;
      3. mayor peso del último batch de la cadena;
      4. mayor attempt_id."""
    by_id = {a["attempt_id"]: a for a in attempts}
    keyed = []
    for aid, attempt in by_id.items():
        chain = chain_of(aid, by_id)
        if chain is not None:
            keyed.append((_rank_key(attempt, chain, by_id), aid))
    keyed.sort(reverse=True)
    return [aid for _, aid in keyed]


def winning_attempt(attempts: list[dict]) -> str | None:
    """Elige el attempt ganador de un job entre los conocidos (ver `rank_attempts`). None si ninguno tiene la
    información completa o si no hay attempts.

    Los batches de la cadena ganadora (y de sus ancestros) son canónicos; el resto queda DISCARDED pero se
    conserva hasta el GC. Los attempts que no aportan ningún batch a la cadena ganadora quedan revocados por
    merge (revocación derivada: no se escribe en el WAL)."""
    ranking = rank_attempts(attempts)
    return ranking[0] if ranking else None


# ---------------------------------------------------------------------------------------------- jobs
def terminal_state(states: Iterable[str]) -> str | None:
    """Estado terminal de un job: el máximo de CANCELADO < FALLIDO < COMPLETADO. None si no hay ninguno."""
    best = -1
    for s in states:
        if s in TERMINAL_ORDER:
            best = max(best, TERMINAL_ORDER.index(s))
    return None if best < 0 else TERMINAL_ORDER[best]


# ---------------------------------------------------------------------------------------------- membership
def merge_membership(states: list[dict]) -> dict:
    """Estado de un nodo a partir de todo lo que se sabe de él (una fila por entrada de membership).

    Por cada incarnation, el estado es el máximo de los vistos (JOINING < ACTIVE < LEAVING < REMOVED): un estado
    avanzado no se revierte. La incarnation vigente es la de alta más reciente, es decir, la que tiene mayor
    `tie` en su entrada más antigua; las anteriores cuentan como REMOVED.

    Devuelve {"incarnation", "status", "address", "incarnations": {incarnation: estado}}, o {} si no hay datos.
    `address` es la de la entrada más reciente de la incarnation vigente que trae una dirección."""
    if not states:
        return {}
    per_inc: dict[str, list[dict]] = {}
    for s in states:
        per_inc.setdefault(s["incarnation"], []).append(s)
    born = {inc: min(x["tie"] for x in rows) for inc, rows in per_inc.items()}
    current = max(born, key=lambda inc: (born[inc], inc))
    status = {inc: max((x["status"] for x in rows), key=MEMBERSHIP_ORDER.index) for inc, rows in per_inc.items()}
    with_address = [x for x in per_inc[current] if x.get("address")]
    address = max(with_address, key=lambda x: x["tie"])["address"] if with_address else None
    return {"incarnation": current, "status": status[current], "address": address,
            "incarnations": {inc: (st if inc == current else REMOVED) for inc, st in status.items()}}


# ---------------------------------------------------------------------------------------------- modelos
def resolve_model_versions(versions: list[dict], ranking: list[str]) -> list[dict]:
    """Decide cuál es la versión canónica de un modelo y marca el resto.

    `ranking` son los attempts del job del mejor al peor (`rank_attempts`). La versión de cada attempt se
    identifica por su `version_id` (= attempt_id), así que dos finalizaciones de un mismo job no chocan de clave y
    no hace falta renombrar ninguna: la canónica es la del mejor attempt entre las no borradas y las demás pasan
    a ORPHANED. Ningún modelo entrenado se pierde. Un attempt que no está en `ranking` (información incompleta)
    queda detrás de los que sí están, ordenado por attempt_id.

    Devuelve una copia de cada versión con `canonical` (bool) y `estado` añadidos, en el orden de `versions`."""
    position = {aid: i for i, aid in enumerate(ranking)}
    alive = [v for v in versions if not v.get("deleted")]
    ranked = [v for v in alive if v["attempt_id"] in position]
    if ranked:
        best = min(ranked, key=lambda v: position[v["attempt_id"]])
    else:
        best = max(alive, key=lambda v: v["attempt_id"], default=None)
    out = []
    for v in versions:
        is_canonical = best is not None and v["version_id"] == best["version_id"]
        out.append({**v, "canonical": is_canonical,
                    "estado": C.VERSION_ENTRENADO if is_canonical else C.VERSION_ORPHANED})
    return out

