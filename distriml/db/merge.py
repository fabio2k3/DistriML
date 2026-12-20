"""Reglas de reconciliación por dominio.

Todas son funciones puras del conjunto de entradas de una clave, conmutativas, asociativas e idempotentes
(o equivalentes a ello): por eso el orden de llegada no cambia el resultado.

    Altas (datasets, jobs, modelos)   unión por id derivado; mismo id con contenido distinto => prevalece la de
                                      menor (peso, entry_id) y la otra queda marcada como conflictiva, sin efectos
    Estado terminal de un job         máximo: CANCELADO < FALLIDO < COMPLETADO
                                      (un modelo entrenado nunca se pierde por una cancelación concurrente)
    last_confirmed_batch              máximo
    Membership                        máximo monótono por (node_id, incarnation): JOINING < ACTIVE < LEAVING < REMOVED
    Entrenamiento                     attempt ganador (ver `winning_attempt`); nunca se mezclan cadenas distintas
"""
from __future__ import annotations


def winning_attempt(attempts: list[dict]) -> str | None:
    """Elige el attempt ganador de un job entre los conocidos. Orden de criterios:
      1. mayor progreso de su cadena de checkpoints (la cadena incluye los batches de su `base` hasta k);
      2. un attempt no revocado gana a uno revocado;
      3. mayor peso del último batch de la cadena;
      4. mayor attempt_id.
    Si el attempt `base` de alguno aún no ha llegado, ese attempt no puede ganar todavía.
    Los batches de la cadena ganadora (y de sus ancestros) son canónicos; el resto queda DISCARDED pero se
    conserva hasta el GC."""
    raise NotImplementedError   # TODO(DB-3)


def chain_progress(attempt_id: str, attempts_by_id: dict[str, dict]) -> int:
    """Longitud de la cadena del attempt: batches de su base hasta k, más los suyos contiguos desde k+1."""
    raise NotImplementedError   # TODO(DB-3)


def merge_membership(states: list[dict]) -> dict:
    """Estado de un nodo: máximo por (node_id, incarnation); la incarnation vigente es la de alta más reciente."""
    raise NotImplementedError   # TODO(DB-3)


def resolve_model_versions(versions: list[dict], winner_attempt: str | None) -> list[dict]:
    """Si una clave (model_id, version) tiene dos artefactos distintos, la conserva el del attempt ganador y
    el otro se renombra con un sufijo y pasa a ORPHANED. Ningún modelo entrenado se pierde."""
    raise NotImplementedError   # TODO(DB-3)
