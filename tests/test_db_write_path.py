"""Camino de escritura con una sola DB (db/write_path.py, DB-5): contador, vc, term, fsync, idempotencia y fallos.

Cada test usa un WAL real en `tmp_path` y se comprueba releyéndolo con otro `WALStore`, para asegurar que lo que
devuelve `submit` ya está en disco y no solo en memoria.
"""
import os
import threading

import pytest

from distriml.common import constants as C, ids
from distriml.common.errors import ContractError
from distriml.db import vclock, wal as W
from distriml.db.state import DerivedState
from distriml.db.wal import WALStore
from distriml.db.write_path import WritePath
from tests.helpers.wal_sim import CLIENT, SimNode, assign, dataset, job

NODE, INC = "db-1", "i1"


class Env:
    """Una DB: WAL en disco + estado derivado + camino de escritura, con reloj y term inyectados."""

    def __init__(self, tmp_path, **kw):
        self.path = tmp_path / "wal.csv"
        self.clock = [1000]
        self.wal = WALStore(self.path)
        self.state = DerivedState()
        self.state.apply_many(self.wal.load())
        kw.setdefault("now_ms", lambda: self.clock[0])
        self.wp = WritePath(NODE, INC, self.wal, self.state, **kw)

    def on_disk(self):
        """Las entradas tal como las vería un arranque nuevo."""
        return WALStore(self.path).load()


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def bare(payload):
    """El payload tal como lo manda un llamador que no pone `at`: lo añade el camino de escritura con su reloj."""
    return {k: v for k, v in payload.items() if k != "at"}


DS_KEY = ids.derive_dataset_id(CLIENT, "req-ds")
JOB_KEY = ids.derive_job_id(CLIENT, "req-job")


# ------------------------------------------------------------------------------------------ una escritura
def test_a_write_gets_the_next_entry_id_a_clock_and_a_term_and_is_on_disk_when_it_returns(tmp_path):
    env = Env(tmp_path, term=lambda: 7)
    env.clock[0] = 4242
    out = env.wp.submit(W.DATASET_CREATED, bare(dataset(DS_KEY)), key=DS_KEY)
    assert out == {"entry_id": (NODE, INC, 1), "created": True}
    (entry,) = env.on_disk()                                         # un arranque nuevo la ve
    assert (entry.entry_id, entry.term, entry.vc, entry.op) == ((NODE, INC, 1), 7, {(NODE, INC): 1}, W.DATASET_CREATED)
    assert entry.payload["key"] == DS_KEY and entry.payload["at"] == 4242     # `at` lo pone el reloj inyectado
    assert env.state.dataset(CLIENT, DS_KEY)["sha256"] == "a" * 64            # y ya se ve en las vistas


def test_counters_and_vector_clock_grow_one_by_one(env):
    ids_ = [env.wp.submit(W.DATASET_CREATED, dataset(f"ds-{i}", sha=str(i) * 64), key=f"ds-{i}")["entry_id"]
            for i in range(1, 6)]
    assert ids_ == [(NODE, INC, n) for n in range(1, 6)]
    entries = env.on_disk()
    assert [e.vc for e in entries] == [{(NODE, INC): n} for n in range(1, 6)]
    assert all(vclock.happened_before(a.vc, b.vc) for a, b in zip(entries, entries[1:]))


def test_the_payload_keeps_a_given_at_and_the_caller_is_not_modified(env):
    original = dataset(DS_KEY, at=555)
    snapshot = dict(original)
    env.wp.submit(W.DATASET_CREATED, original, key=DS_KEY)
    assert env.on_disk()[0].payload["at"] == 555 and original == snapshot      # no se toca el diccionario recibido


def test_every_write_is_fsynced_before_returning(tmp_path, monkeypatch):
    calls = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (calls.append(fd), real(fd))[1])
    env = Env(tmp_path)
    before = len(calls)
    env.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)
    assert len(calls) > before


def test_internal_operations_need_no_key(env):
    env.wp.submit(W.JOB_CREATED, job(JOB_KEY, dataset_id=DS_KEY), key=JOB_KEY)
    out = env.wp.submit(W.JOB_ASSIGNED, assign("a1", JOB_KEY))               # sin `key`: no hay petición que reintentar
    assert out["created"] and "key" not in env.on_disk()[-1].payload
    again = env.wp.submit(W.JOB_ASSIGNED, assign("a1", JOB_KEY))             # dos asignaciones iguales son dos entradas
    assert again["created"] and again["entry_id"] != out["entry_id"]


def test_a_client_flow_through_the_write_path_ends_in_the_expected_state(env):
    env.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)
    env.wp.submit(W.JOB_CREATED, job(JOB_KEY, dataset_id=DS_KEY), key=JOB_KEY)
    cancel_key = ids.derive_cancel_id(CLIENT, "req-cancel")
    out = env.wp.submit(W.JOB_CANCELLED, {"job_id": JOB_KEY}, key=cancel_key)
    assert env.state.job(JOB_KEY)["estado"] == C.CANCELADO
    assert env.state.request_entry(cancel_key) == out["entry_id"]
    assert env.state.request_entry(JOB_KEY) == (NODE, INC, 2)


# ------------------------------------------------------------------------------------------ idempotencia
def test_a_retried_request_returns_the_same_entry_and_writes_nothing(env):
    first = env.wp.submit(W.DATASET_CREATED, bare(dataset(DS_KEY)), key=DS_KEY)
    env.clock[0] = 9999                                              # el reintento llega más tarde: otro `at`
    retry = env.wp.submit(W.DATASET_CREATED, bare(dataset(DS_KEY)), key=DS_KEY)
    assert env.on_disk()[0].payload["at"] == 1000
    assert retry == {"entry_id": first["entry_id"], "created": False}
    assert len(env.on_disk()) == 1 and len(env.state) == 1
    nxt = env.wp.submit(W.DATASET_CREATED, dataset("ds-2", sha="b" * 64), key="ds-2")
    assert nxt["entry_id"] == (NODE, INC, 2)                         # el reintento no gastó contador


def test_a_retry_through_as_ca_returns_the_original_entry(env):
    first = env.wp.as_ca(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)
    assert env.wp.as_ca(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY) == first
    assert len(env.on_disk()) == 1


def test_the_same_id_with_other_content_is_a_409_and_writes_nothing(env):
    env.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)
    for changed in (dataset(DS_KEY, sha="f" * 64), dataset(DS_KEY, name="otro")):
        with pytest.raises(ContractError) as err:
            env.wp.submit(W.DATASET_CREATED, changed, key=DS_KEY)
        assert (err.value.status, err.value.reason) == (409, "request_id_reused")
    assert len(env.on_disk()) == 1


def test_the_same_key_for_another_operation_is_a_409(env):
    env.wp.submit(W.JOB_CANCELLED, {"job_id": "j"}, key="k1")
    with pytest.raises(ContractError) as err:
        env.wp.submit(W.JOB_FAILED, {"job_id": "j"}, key="k1")
    assert err.value.status == 409 and len(env.on_disk()) == 1


def test_creation_without_key_is_idempotent_by_its_derived_id(env):
    a = env.wp.submit(W.JOB_CREATED, job(JOB_KEY, dataset_id=DS_KEY))
    b = env.wp.submit(W.JOB_CREATED, job(JOB_KEY, dataset_id=DS_KEY))
    assert (a["created"], b["created"], a["entry_id"] == b["entry_id"]) == (True, False, True)
    with pytest.raises(ContractError):
        env.wp.submit(W.JOB_CREATED, job(JOB_KEY, dataset_id=DS_KEY, total=99))


def test_idempotency_survives_a_restart(tmp_path):
    e1 = Env(tmp_path)
    first = e1.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)
    e1.wal.close()
    e2 = Env(tmp_path)
    assert e2.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY) == {"entry_id": first["entry_id"], "created": False}
    with pytest.raises(ContractError):
        e2.wp.submit(W.DATASET_CREATED, dataset(DS_KEY, sha="e" * 64), key=DS_KEY)


# ------------------------------------------------------------------------------------------ validación
@pytest.mark.parametrize("op,payload", [
    (W.DATASET_CREATED, {"dataset_id": "x"}),                                    # faltan campos
    (W.DATASET_CREATED, dataset("x", size="grande")),                            # tipo erróneo
    (W.JOB_CREATED, job("j", hyperparams=[])),
    (W.JOB_CANCELLED, {"job_id": ""}),
    (W.JOB_CANCELLED, {"job_id": "j", "at": "ayer"}),
    ("NO_EXISTE", {"job_id": "j"}),
])
def test_an_invalid_payload_is_refused_before_anything_is_written(env, op, payload):
    with pytest.raises(ValueError):
        env.wp.submit(op, payload, key="k")
    assert env.on_disk() == [] and len(env.state) == 0
    assert env.wp.submit(W.JOB_CANCELLED, {"job_id": "j"}, key="k")["entry_id"] == (NODE, INC, 1)   # contador intacto


def test_a_payload_with_another_key_is_refused(env):
    with pytest.raises(ValueError):
        env.wp.submit(W.JOB_CANCELLED, {"job_id": "j", "key": "otra"}, key="k")
    assert env.on_disk() == []


# ------------------------------------------------------------------------------------------ coordinador y R0
def test_without_a_coordinator_the_write_is_a_503_no_ca_and_writes_nothing(tmp_path):
    env = Env(tmp_path, current_ca=lambda: None)
    with pytest.raises(ContractError) as err:
        env.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)
    assert (err.value.status, err.value.reason) == (503, "no_ca") and err.value.retry_after
    assert env.on_disk() == []


def test_as_ca_also_refuses_when_this_node_is_not_the_coordinator_with_a_lease(tmp_path):
    ca = [NODE]
    env = Env(tmp_path, current_ca=lambda: ca[0])
    env.wp.as_ca(W.JOB_CANCELLED, {"job_id": "j"}, key="k1")
    for other in (None, "db-0"):
        ca[0] = other
        with pytest.raises(ContractError) as err:
            env.wp.as_ca(W.JOB_CANCELLED, {"job_id": "j2"}, key="k2")
        assert (err.value.status, err.value.reason) == (503, "no_ca")
    assert len(env.on_disk()) == 1
    assert env.wp.as_ca(W.JOB_CANCELLED, {"job_id": "j"}, key="k1").entry_id == (NODE, INC, 1)   # un reintento sí


def test_a_retry_is_answered_even_when_there_is_no_coordinator_any_more(tmp_path):
    ca = ["db-1"]
    env = Env(tmp_path, current_ca=lambda: ca[0])
    first = env.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)
    ca[0] = None
    assert env.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)["entry_id"] == first["entry_id"]


def test_with_a_single_reachable_node_the_local_copy_is_enough_even_if_the_view_names_only_itself(tmp_path):
    env = Env(tmp_path, reachable=lambda: frozenset({NODE}), current_ca=lambda: NODE)
    assert env.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)["created"]


def test_more_than_one_reachable_node_is_refused_explicitly_instead_of_confirming_without_a_majority(tmp_path):
    env = Env(tmp_path, reachable=lambda: frozenset({NODE, "db-2"}))
    with pytest.raises(NotImplementedError):
        env.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)
    assert env.on_disk() == [] and len(env.state) == 0                # no se escribió nada ni se consumió contador


def test_a_view_that_does_not_list_this_node_still_counts_it_in_r0(tmp_path):
    env = Env(tmp_path, reachable=lambda: frozenset({"db-2"}))
    with pytest.raises(NotImplementedError):                           # R0 = {db-1, db-2}, no un solo nodo
        env.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)
    assert env.on_disk() == []


def test_a_coordinator_that_is_another_node_is_refused_explicitly(tmp_path):
    env = Env(tmp_path, current_ca=lambda: "db-0")
    with pytest.raises(NotImplementedError):
        env.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)
    assert env.on_disk() == []


def test_the_default_coordinator_is_the_lowest_reachable_id(tmp_path):
    env = Env(tmp_path, reachable=lambda: frozenset({"db-0", NODE}))
    with pytest.raises(NotImplementedError):                           # db-0 < db-1: el CA sería otro
        env.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)


# ------------------------------------------------------------------------------------------ fallos de disco
def test_a_failed_disk_write_changes_nothing_and_the_next_write_reuses_the_counter(env, monkeypatch):
    real = env.wal.append
    boom = {"on": True}

    def flaky(entry):
        if boom["on"]:
            raise OSError("disco lleno")
        return real(entry)

    monkeypatch.setattr(env.wal, "append", flaky)
    with pytest.raises(OSError):
        env.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)
    assert len(env.state) == 0 and env.on_disk() == []
    boom["on"] = False
    out = env.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)
    assert out == {"entry_id": (NODE, INC, 1), "created": True}
    assert env.on_disk()[0].vc == {(NODE, INC): 1}


# ------------------------------------------------------------------------------------------ reinicio y sync
def test_after_a_restart_the_counter_and_the_clock_continue_where_they_were(tmp_path):
    e1 = Env(tmp_path)
    for i in (1, 2, 3):
        e1.wp.submit(W.DATASET_CREATED, dataset(f"ds-{i}", sha=str(i) * 64), key=f"ds-{i}")
    e1.wal.close()
    e2 = Env(tmp_path)
    out = e2.wp.submit(W.DATASET_CREATED, dataset("ds-4", sha="4" * 64), key="ds-4")
    assert out["entry_id"] == (NODE, INC, 4)
    entries = e2.on_disk()
    assert [e.entry_id[2] for e in entries] == [1, 2, 3, 4] and entries[-1].vc == {(NODE, INC): 4}
    assert all(vclock.happened_before(a.vc, b.vc) for a, b in zip(entries, entries[1:]))


def test_a_restart_with_a_new_incarnation_starts_its_own_counter_but_keeps_the_clock_of_what_it_knows(tmp_path):
    e1 = Env(tmp_path)
    e1.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)
    e1.wal.close()
    wal, state = WALStore(tmp_path / "wal.csv"), DerivedState()
    state.apply_many(wal.load())
    wp = WritePath(NODE, "i2", wal, state, now_ms=lambda: 1)
    out = wp.submit(W.DATASET_CREATED, dataset("ds-2", sha="2" * 64), key="ds-2")
    assert out["entry_id"] == (NODE, "i2", 1)
    assert WALStore(tmp_path / "wal.csv").load()[-1].vc == {(NODE, INC): 1, (NODE, "i2"): 1}


def test_entries_from_other_nodes_that_were_observed_causally_precede_the_next_write(env):
    other = SimNode("db-2", "x1")
    foreign = [other.create(W.DATASET_CREATED, dataset("far", sha="9" * 64)),
               other.create(W.DATASET_CREATED, dataset("far2", sha="8" * 64))]
    env.wp.observe(*foreign)
    env.wp.observe(*foreign)                                         # idempotente
    env.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)
    mine = env.on_disk()[0]
    assert mine.vc == {("db-2", "x1"): 2, (NODE, INC): 1}
    assert all(vclock.happened_before(f.vc, mine.vc) for f in foreign)


def test_entries_already_in_the_wal_from_other_nodes_are_part_of_the_clock_at_startup(tmp_path):
    seed = WALStore(tmp_path / "wal.csv")
    other = SimNode("db-2", "x1")
    foreign = other.create(W.DATASET_CREATED, dataset("far", sha="9" * 64))
    seed.append(foreign)
    seed.close()
    env = Env(tmp_path)
    env.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)
    assert vclock.happened_before(foreign.vc, env.on_disk()[-1].vc)


# ------------------------------------------------------------------------------------------ concurrencia
def run_threads(n, target):
    errors, barrier = [], threading.Barrier(n)

    def wrap(i):
        barrier.wait()
        try:
            target(i)
        except Exception as exc:                                     # noqa: BLE001 - se re-lanza abajo
            errors.append(exc)

    threads = [threading.Thread(target=wrap, args=(i,)) for i in range(n)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors, errors


def test_concurrent_writes_get_contiguous_counters_and_a_causal_chain(env):
    n = 16
    run_threads(n, lambda i: env.wp.submit(W.DATASET_CREATED, dataset(f"ds-{i}", sha=f"{i:02d}" * 32), key=f"ds-{i}"))
    entries = env.on_disk()
    assert sorted(e.entry_id[2] for e in entries) == list(range(1, n + 1))
    assert [e.entry_id[2] for e in entries] == list(range(1, n + 1))     # y se escribieron en ese orden
    assert all(e.vc == {(NODE, INC): e.entry_id[2]} for e in entries)
    assert len(env.state.datasets(CLIENT)) == n


def test_the_same_request_from_many_threads_creates_exactly_one_entry(env):
    results = []
    run_threads(12, lambda i: results.append(env.wp.submit(W.DATASET_CREATED, dataset(DS_KEY), key=DS_KEY)))
    assert sum(r["created"] for r in results) == 1 and {r["entry_id"] for r in results} == {(NODE, INC, 1)}
    assert len(env.on_disk()) == 1
