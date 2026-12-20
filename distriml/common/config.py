"""Configuración común del sistema.

Se puede sobrescribir con variables de entorno DISTRIML_* o con `load_config(**overrides)`.
Los tiempos son los de la tabla de parámetros del diseño; todos son configurables.
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    # Identidad del nodo
    node_id: str = ""                           # obligatorio, único y ordenable; el menor id alcanzable es el coordinador
    cluster_id: str = "distriml"                # evita mezclar dos despliegues distintos en la misma red
    advertise_address: str = ""                 # host:puerto con el que otros nodos llegan a este
    data_dir: Path = Path("./runtime")          # raíz del disco del nodo (WAL, artefactos, ip-cache)
    api_host: str = "0.0.0.0"
    api_port: int = 8080
    log_level: str = "INFO"                     # INFO | DEBUG | WARNING (ver common/log.py)

    # Descubrimiento
    dns_name: str = ""                          # nombre que resuelve a las DBs del cluster ("" = sin DNS)
    seeds: tuple[str, ...] = ()                 # direcciones host:puerto estáticas para el primer arranque
    t_disc_ms: int = 10_000                     # cada cuánto se re-resuelve el DNS y se reintentan candidatas

    # Sincronización y coordinación entre DBs
    t_sync_ms: int = 2_000                      # ronda de sync entre DBs
    t_fail_ms: int = 6_000                      # sin digest durante este tiempo => nodo FAILED (3 × t_sync)
    t_confirm_ms: int = 4_000                   # espera máxima de ACKs antes de responder 503 no_confirm
    t_lease_ms: int = 10_000                    # lease del coordinador de asignación
    t_stable_ms: int = 10_000                   # tiempo que un nodo de menor id debe ser estable para relevar al coordinador
    t_gap_ms: int = 20_000                      # antes de cerrar un hueco de una incarnation que ya no volverá
    epsilon_ms: int = 1_000                     # margen por deriva de relojes (10 % del lease)

    # Workers
    lease_duration_ms: int = 10_000             # tiempo que un attempt conserva su lease sin renovar
    renew_interval_ms: int = 3_333              # cada cuánto renueva el worker (un tercio del lease)
    request_poll_interval_ms: int = 2_000       # cada cuánto pide trabajo un worker ocioso

    # Reintentos por job
    max_attempts: int = 5                       # máximo de errores de entrenamiento reportados por workers
    max_lost: int = 20                          # máximo de pérdidas de contacto (lease vencido)
    max_unstarted: int = 50                     # máximo de asignaciones que no llegan a arrancar (nunca renovó / sin artefacto)
    k_ckpt: int = 1                             # batches entre checkpoints

    max_dataset_bytes: int = 5 * 1024 * 1024    # tamaño máximo de un dataset subido


_ENV = {
    "DISTRIML_NODE_ID": ("node_id", str),
    "DISTRIML_CLUSTER_ID": ("cluster_id", str),
    "DISTRIML_ADVERTISE": ("advertise_address", str),
    "DISTRIML_DATA_DIR": ("data_dir", Path),
    "DISTRIML_API_HOST": ("api_host", str),
    "DISTRIML_API_PORT": ("api_port", int),
    "DISTRIML_LOG_LEVEL": ("log_level", str),
    "DISTRIML_DNS_NAME": ("dns_name", str),
    "DISTRIML_SEEDS": ("seeds", lambda s: tuple(x.strip() for x in s.split(",") if x.strip())),
    "DISTRIML_T_DISC_MS": ("t_disc_ms", int),
    "DISTRIML_T_SYNC_MS": ("t_sync_ms", int),
    "DISTRIML_T_FAIL_MS": ("t_fail_ms", int),
    "DISTRIML_T_CONFIRM_MS": ("t_confirm_ms", int),
    "DISTRIML_T_LEASE_MS": ("t_lease_ms", int),
    "DISTRIML_T_STABLE_MS": ("t_stable_ms", int),
    "DISTRIML_T_GAP_MS": ("t_gap_ms", int),
    "DISTRIML_EPSILON_MS": ("epsilon_ms", int),
    "DISTRIML_LEASE_MS": ("lease_duration_ms", int),
    "DISTRIML_RENEW_MS": ("renew_interval_ms", int),
    "DISTRIML_POLL_MS": ("request_poll_interval_ms", int),
    "DISTRIML_MAX_ATTEMPTS": ("max_attempts", int),
    "DISTRIML_MAX_LOST": ("max_lost", int),
    "DISTRIML_MAX_UNSTARTED": ("max_unstarted", int),
    "DISTRIML_K_CKPT": ("k_ckpt", int),
}


def load_config(**overrides) -> Config:
    values: dict = {}
    for var, (field, cast) in _ENV.items():
        if var in os.environ:
            values[field] = cast(os.environ[var])
    values.update({k: v for k, v in overrides.items() if v is not None})
    if "data_dir" in values:
        values["data_dir"] = Path(values["data_dir"])
    if "seeds" in values:
        values["seeds"] = tuple(values["seeds"])
    return dataclasses.replace(Config(), **values)
