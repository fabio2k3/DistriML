"""Inferencia sobre modelos propios y estadísticas de uso.

Reutilizar `db/inference.py` y el caché de modelos del prototipo. Cualquier DB atiende `predict`
desde su estado derivado local y su almacén de artefactos; si no tiene el artefacto lo reclama a otra DB.

Estadísticas: G-Counter por nodo fuera del WAL: clave (model_id, version, minute, node_id, incarnation) ->
(count, latency_sum). Cada nodo incrementa solo sus claves y las difunde en el Digest; el merge es el máximo por
clave (idempotente) y el total es la suma sobre (node_id, incarnation).
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from collections import OrderedDict
from typing import Callable

from distriml.common import algorithms, catalog, ids
from distriml.common.errors import bad_request, not_found
from distriml.common.log import get_logger

_CACHE_SIZE = 16
log = get_logger("db")


class InferenceService:
    def __init__(self, node, now_ms: Callable[[], int] = ids.now_ms):
        """`node` aporta `state`, `store`, `cfg`, `node_id` e `incarnation`."""
        self.node = node
        self._now_ms = now_ms
        self._lock = threading.Lock()
        self._models: OrderedDict[str, dict] = OrderedDict()   # sha256 -> modelo ya cargado
        self._path = node.cfg.data_dir / "inference-stats.json"
        # (model_id, version_id, minute, node_id, incarnation) -> (count, latency_sum)
        self._counters: dict[tuple, tuple[int, float]] = {}
        self._load()

    # elección de modelo y versión
    def _version(self, client_id: str, model_id: str, version_id: str | None, version: int | None) -> tuple[dict, dict]:
        """(modelo, versión pedida). Un modelo ajeno e inexistente se responden igual (404)."""
        state = self.node.state
        model = state.model(model_id) if isinstance(model_id, str) else None
        if model is None or state.model_client(model_id) != client_id:
            raise not_found()
        for v in state.model_versions(model_id):
            if version_id is not None:
                found = v["version_id"] == version_id
            else:                       # sin version_i => la canónica (y, si se pide, con ese número)
                found = v["canonical"] and (version is None or v["version"] == version)
            if found:
                return model, v
        raise not_found()

    def _load_model(self, sha256: str) -> dict:
        """El artefacto se direcciona por contenido, así que la copia en caché nunca queda anticuada."""
        with self._lock:
            if sha256 in self._models:
                self._models.move_to_end(sha256)
                return self._models[sha256]
        model = algorithms.deserialize_state(self.node.store.get(sha256))   # 503 si falta o está dañado
        with self._lock:
            self._models[sha256] = model
            while len(self._models) > _CACHE_SIZE:
                self._models.popitem(last=False)
        return model

    # predicción
    def predict(self, client_id: str, model_id: str, input: dict,
                version_id: str | None = None, version: int | None = None) -> dict:
        start = time.perf_counter()
        model, chosen = self._version(client_id, model_id, version_id, version)
        features = input.get("features") if isinstance(input, dict) else None
        if features is None:
            raise bad_request("invalid_input", "input.features es obligatorio")
        loaded = self._load_model(chosen["sha256"])
        algorithm = catalog.get(model["model_def_id"]).algorithm
        prediction = algorithms.predict(loaded, algorithm, features)       # 400 si no encajan
        result = {"prediction": prediction, "version_id": chosen["version_id"], "sha256": chosen["sha256"]}
        label = algorithms.label_of(loaded, prediction)
        if label is not None:
            result["label"] = label
        self._count(model_id, chosen["version_id"], (time.perf_counter() - start) * 1000)
        return result

    # estadísticas (G-Counter)
    def _count(self, model_id: str, version_id: str, latency_ms: float) -> None:
        key = (model_id, version_id, self._now_ms() // 60_000, self.node.node_id, self.node.incarnation)
        with self._lock:
            count, total = self._counters.get(key, (0, 0.0))
            self._counters[key] = (count + 1, total + latency_ms)
            self._save()

    def _rows(self) -> list[list]:
        return [[*key, *value] for key, value in self._counters.items()]

    def stats_delta(self) -> dict:
        """Todos los contadores que conoce este nodo, para enviarlos en el Digest."""
        with self._lock:
            return {"counters": self._rows()}

    def _merge(self, rows: list) -> None:
        for *key, count, total in rows:
            key = tuple(key)
            if count > self._counters.get(key, (0, 0.0))[0]:   # máximo por clave => repetir no suma
                self._counters[key] = (count, total)

    def merge_stats(self, delta: dict) -> None:
        with self._lock:
            self._merge(delta.get("counters", []))
            self._save()

    def model_stats(self, client_id: str, model_id: str, version_id: str | None,
                    from_minute: int | None, to_minute: int | None) -> dict:
        _, chosen = self._version(client_id, model_id, version_id, None)
        per_minute: dict[int, tuple[int, float]] = {}
        with self._lock:
            for (mid, vid, minute, _node, _inc), (count, total) in self._counters.items():
                if (mid, vid) != (model_id, chosen["version_id"]):
                    continue
                if (from_minute is not None and minute < from_minute) or (to_minute is not None and minute > to_minute):
                    continue
                old = per_minute.get(minute, (0, 0.0))
                per_minute[minute] = (old[0] + count, old[1] + total)
        calls = sum(c for c, _ in per_minute.values())
        latency = sum(t for _, t in per_minute.values())
        return {"model_id": model_id, "version_id": chosen["version_id"], "total_calls": calls,
                "mean_latency_ms": latency / calls if calls else 0.0,
                "por_minuto": [{"minute": m, "count": c, "mean_latency_ms": t / c}
                               for m, (c, t) in sorted(per_minute.items())]}


    # Los contadores se guardan para que un reinicio con el disco intacto (misma incarnation) no los reinicie:
    # con el máximo por clave, volver a contar desde cero perdería llamadas. Sin fsync: son estadísticas.
    def _load(self) -> None:
        try:
            self._merge(json.loads(self._path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError) as exc:
            log.warning("no se pudieron leer las estadísticas: %s", exc)

    def _save(self) -> None:
        """Escritura atómica. Se llama con el candado cogido."""
        try:
            fd, tmp = tempfile.mkstemp(dir=self._path.parent, prefix=".tmp-")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self._rows(), fh)
            os.replace(tmp, self._path)
        except OSError as exc:              # una predicción ya hecha no falla por las estadísticas
            log.warning("no se pudieron guardar las estadísticas: %s", exc)