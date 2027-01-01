"""Estado derivado (db/state.py, DB-2): Resolve es una función pura del CONJUNTO de entradas.

La propiedad central es que aplicar las mismas entradas en cualquier orden, de una en una o por lotes, deja
exactamente las mismas tablas. El resto son escenarios del diseño: ciclo de vida de un job, caída de worker,
particiones con dos attempts, cancelación contra finalización, revocaciones causales, conflictos de altas,
membership, borrado de versiones y entradas mal formadas.
"""
import random

import pytest

from distriml.common import constants as C
from distriml.db import wal as W
from distriml.db.state import REVOKED_BY_MERGE, DerivedState, payload_error
from distriml.db.wal import WALEntry, WALStore
from tests.helpers.wal_sim import (CLIENT, OTHER_CLIENT, SimNode, assign, batch, complete, dataset, delete_version,
                                   job, member, model_id_of, revoke)

JID = "job-1"
MID = model_id_of(JID)


def build(*entries) -> DerivedState:
    state = DerivedState()
    for e in entries:
        state.apply(e)
    return state


def lifecycle(node=None, total=3):
    """dataset + job + attempt a1 con todos sus batches + cierre, todo en un único coordinador."""
    n = node or SimNode()
    es = [n.create(W.DATASET_CREATED, dataset()), n.create(W.JOB_CREATED, job(total=total)),
          n.create(W.JOB_ASSIGNED, assign("a1"))]
    es += [n.create(W.BATCH_CONFIRMED, batch("a1", k)) for k in range(1, total + 1)]
    es.append(n.create(W.JOB_COMPLETED, complete("a1")))
    return n, es


# ------------------------------------------------------------------------------------------ ciclo de vida
def test_job_lifecycle_in_a_single_coordinator():
    n = SimNode()
    state = DerivedState()
    assert state.apply(n.create(W.DATASET_CREATED, dataset())) == {"dataset:ds-1"}
    state.apply(n.create(W.JOB_CREATED, job()))
    v = state.job(JID)
    assert (v["estado"], v["last_confirmed_batch"], v["attempt_vigente"], v["attempts"]) == (C.PENDIENTE, 0, None, [])
    assert v["total_batches"] == 3 and v["hyperparams"]["batch_size"] == 4 and v["created_at"] == 2000
    (pending,) = state.pending_jobs()
    assert (pending["job_id"], pending["next_batch"], pending["base"], pending["client_id"]) == (JID, 1, None, CLIENT)

    state.apply(n.create(W.JOB_ASSIGNED, assign("a1", worker="w7")))
    v = state.job(JID)
    assert (v["estado"], v["attempt_vigente"]) == (C.EN_EJECUCION, "a1")
    assert v["attempts"] == [{"attempt_id": "a1", "worker_id": "w7", "estado": C.ATTEMPT_ACTIVO,
                              "revoke_reason": None, "base_batch": 0, "created_at": 3000}]
    assert state.pending_jobs() == []
    assert state.attempt("a1")["estado"] == C.ATTEMPT_ACTIVO and state.attempt("a1")["lease_duration_ms"] == 5000

    for k in (1, 2):
        state.apply(n.create(W.BATCH_CONFIRMED, batch("a1", k)))
    assert state.job(JID)["last_confirmed_batch"] == 2
    assert [b["batch_idx"] for b in state.batches(JID)] == [1, 2]
    assert state.batch(JID, 2)["metrics"] == {"n": 2, "score": 0.5} and state.batch(JID, 3) is None

    state.apply(n.create(W.BATCH_CONFIRMED, batch("a1", 3)))
    state.apply(n.create(W.JOB_COMPLETED, complete("a1")))
    v = state.job(JID)
    assert (v["estado"], v["model_id"], v["canonical_version_id"], v["model_version"], v["completed_at"]) == (
        C.COMPLETADO, MID, "a1", 1, 9000)
    assert v["attempt_vigente"] is None and v["attempts"][0]["estado"] == C.ATTEMPT_REVOCADO
    assert v["attempts"][0]["revoke_reason"] is None
    assert state.model(MID) == {"model_id": MID, "job_id": JID, "model_def_id": "md-1", "canonical_version_id": "a1",
                                "versions": 1, "created_at": 9000, "metrics": {"accuracy": 0.9}}
    (version,) = state.model_versions(MID)
    assert version == {"model_id": MID, "version_id": "a1", "version": 1, "job_id": JID, "model_def_id": "md-1",
                       "estado": C.VERSION_ENTRENADO, "canonical": True, "sha256": "model-a1".ljust(64, "0"),
                       "metrics": {"accuracy": 0.9}}
    assert state.model_version(MID, "a1") == version and state.model_version(MID, "nope") is None


def test_views_match_the_client_contract_shapes():
    _, es = lifecycle()
    state = build(*es)
    assert state.jobs(CLIENT) == [{"job_id": JID, "dataset_id": "ds-1", "model_def_id": "md-1",
                                   "estado": C.COMPLETADO, "last_confirmed_batch": 3, "total_batches": 3}]
    assert state.datasets(CLIENT) == [{"dataset_id": "ds-1", "name": "iris", "sha256": "a" * 64, "size": 100}]
    assert [m["model_id"] for m in state.models(CLIENT)] == [MID]
    row = state.dataset(CLIENT, "ds-1")
    assert (row["n_rows"], row["n_features"], row["classes"], row["feature_std"]) == (10, 2, [0, 1], [1.0, 1.0])


def test_every_client_only_sees_its_own_resources():
    _, es = lifecycle()
    state = build(*es)
    assert state.dataset(OTHER_CLIENT, "ds-1") is None and state.datasets(OTHER_CLIENT) == []
    assert state.jobs(OTHER_CLIENT) == [] and state.models(OTHER_CLIENT) == []
    assert state.job_client(JID) == CLIENT and state.model_client(MID) == CLIENT
    assert state.job_client("nope") is None and state.model_client("nope") is None


def test_apply_is_idempotent_and_reports_the_touched_keys():
    n = SimNode()
    e1, e2 = n.create(W.DATASET_CREATED, dataset()), n.create(W.JOB_CREATED, job())
    state = DerivedState()
    assert state.apply(e1) == {"dataset:ds-1"} and state.apply(e2) == {"job:job-1"}
    before = state.snapshot()
    assert state.apply(e1) == set() and state.apply(e2) == set() and len(state) == 2
    assert state.snapshot() == before and state.contains(e1.entry_id)


def test_request_entry_lets_a_retry_get_exactly_the_same_entry_id():
    n, es = lifecycle()
    state = build(*es)
    assert state.request_entry("ds-1") == es[0].entry_id and state.request_entry(JID) == es[1].entry_id
    assert state.request_entry("nope") is None
    cancel = n.create(W.JOB_CANCELLED, {"job_id": JID, "key": "cancel-key"})
    state.apply(cancel)
    assert state.request_entry("cancel-key") == cancel.entry_id


def test_dataset_by_sha_finds_the_oldest_copy_of_the_same_content():
    n = SimNode()
    first = n.create(W.DATASET_CREATED, dataset("ds-1", sha="b" * 64))
    second = n.create(W.DATASET_CREATED, dataset("ds-2", sha="b" * 64))
    state = build(second, first)
    assert state.dataset_by_sha(CLIENT, "b" * 64)["dataset_id"] == "ds-1"
    assert state.dataset_by_sha(OTHER_CLIENT, "b" * 64) is None and state.dataset_by_sha(CLIENT, "z" * 64) is None
    assert [d["dataset_id"] for d in state.datasets(CLIENT)] == ["ds-1", "ds-2"]


# ------------------------------------------------------------------------------------------ caída de worker
def test_lost_worker_returns_the_job_to_pending_from_the_last_checkpoint():
    n = SimNode()
    state = build(n.create(W.DATASET_CREATED, dataset()), n.create(W.JOB_CREATED, job(total=5)),
                  n.create(W.JOB_ASSIGNED, assign("a1")), n.create(W.BATCH_CONFIRMED, batch("a1", 1)),
                  n.create(W.BATCH_CONFIRMED, batch("a1", 2, sha="f" * 64)),
                  n.create(W.ATTEMPT_REVOKED, revoke("a1", C.WORKER_LOST)))
    v = state.job(JID)
    assert (v["estado"], v["attempt_vigente"], v["lost_count"], v["attempts_count"]) == (C.PENDIENTE, None, 1, 0)
    assert v["attempts"][0]["estado"] == C.ATTEMPT_REVOCADO and v["attempts"][0]["revoke_reason"] == C.WORKER_LOST
    (p,) = state.pending_jobs()
    assert p["next_batch"] == 3 and p["base"] == {"attempt_id": "a1", "batch_idx": 2, "checkpoint_sha256": "f" * 64}
    assert p["lost_count"] == 1

    state.apply(n.create(W.JOB_ASSIGNED, assign("a2", worker="w2", base=("a1", 2))))
    state.apply(n.create(W.BATCH_CONFIRMED, batch("a2", 3)))
    state.apply(n.create(W.BATCH_CONFIRMED, batch("a2", 4)))
    v = state.job(JID)
    assert (v["estado"], v["attempt_vigente"], v["last_confirmed_batch"]) == (C.EN_EJECUCION, "a2", 4)
    assert [(a["attempt_id"], a["estado"]) for a in v["attempts"]] == [("a1", C.ATTEMPT_REVOCADO), ("a2", C.ATTEMPT_ACTIVO)]
    assert [(b["attempt_id"], b["batch_idx"]) for b in state.batches(JID)] == [("a1", 1), ("a1", 2), ("a2", 3), ("a2", 4)]
    assert state.attempt("a1")["estado"] == C.ATTEMPT_REVOCADO and state.attempt("a2")["estado"] == C.ATTEMPT_ACTIVO


def test_revocation_reasons_feed_separate_counters():
    n = SimNode()
    es = [n.create(W.DATASET_CREATED, dataset()), n.create(W.JOB_CREATED, job())]
    for i, reason in enumerate([C.WORKER_ERROR, C.WORKER_ERROR, C.WORKER_LOST, C.NEVER_STARTED,
                                C.ARTIFACT_UNAVAILABLE, C.CANCEL], start=1):
        es.append(n.create(W.JOB_ASSIGNED, assign(f"a{i}")))
        es.append(n.create(W.ATTEMPT_REVOKED, revoke(f"a{i}", reason)))
    v = build(*es).job(JID)
    assert (v["attempts_count"], v["lost_count"], v["unstarted_count"]) == (2, 1, 2)    # CANCEL no cuenta
    assert v["estado"] == C.PENDIENTE                      # el estado terminal lo escribe el coordinador (JOB_FAILED)


def test_the_same_attempt_revoked_twice_counts_once():
    n = SimNode()
    other = SimNode("db-2")
    es = [n.create(W.JOB_CREATED, job()), n.create(W.JOB_ASSIGNED, assign("a1"))]
    other.receive(*es)
    es += [n.create(W.ATTEMPT_REVOKED, revoke("a1", C.WORKER_LOST)),
           other.create(W.ATTEMPT_REVOKED, revoke("a1", C.WORKER_LOST))]
    assert build(*es).job(JID)["lost_count"] == 1


def test_failed_job_is_terminal_and_keeps_its_progress():
    n = SimNode()
    state = build(n.create(W.JOB_CREATED, job()), n.create(W.JOB_ASSIGNED, assign("a1")),
                  n.create(W.BATCH_CONFIRMED, batch("a1", 1)), n.create(W.ATTEMPT_REVOKED, revoke("a1", C.WORKER_ERROR)),
                  n.create(W.JOB_FAILED, {"job_id": JID, "at": 7000}))
    v = state.job(JID)
    assert (v["estado"], v["completed_at"], v["last_confirmed_batch"], v["attempt_vigente"]) == (C.FALLIDO, 7000, 1, None)
    assert state.pending_jobs() == [] and state.model(MID) is None


# ------------------------------------------------------------------------------------------ particiones y merge
def partitioned_job(a_batches, b_batches, a_revoked=False, b_revoked=False):
    """Dos coordinadores que asignan el mismo job sin verse: db-1 con a1 y db-2 con a2."""
    root = SimNode("db-0")
    base = [root.create(W.DATASET_CREATED, dataset()), root.create(W.JOB_CREATED, job(total=6))]
    left, right = SimNode("db-1"), SimNode("db-2")
    left.receive(*base)
    right.receive(*base)
    es = list(base)
    es.append(left.create(W.JOB_ASSIGNED, assign("a1", worker="wl")))
    es += [left.create(W.BATCH_CONFIRMED, batch("a1", k)) for k in range(1, a_batches + 1)]
    if a_revoked:
        es.append(left.create(W.ATTEMPT_REVOKED, revoke("a1", C.WORKER_LOST)))
    es.append(right.create(W.JOB_ASSIGNED, assign("a2", worker="wr")))
    es += [right.create(W.BATCH_CONFIRMED, batch("a2", k)) for k in range(1, b_batches + 1)]
    if b_revoked:
        es.append(right.create(W.ATTEMPT_REVOKED, revoke("a2", C.WORKER_LOST)))
    return es


def test_partition_the_attempt_with_more_progress_wins_and_the_other_is_revoked_by_merge():
    state = build(*partitioned_job(a_batches=2, b_batches=4))
    v = state.job(JID)
    assert (v["estado"], v["attempt_vigente"], v["last_confirmed_batch"]) == (C.EN_EJECUCION, "a2", 4)
    reasons = {a["attempt_id"]: (a["estado"], a["revoke_reason"]) for a in v["attempts"]}
    assert reasons == {"a1": (C.ATTEMPT_REVOCADO, REVOKED_BY_MERGE), "a2": (C.ATTEMPT_ACTIVO, None)}
    assert state.attempt("a1")["estado"] == C.ATTEMPT_REVOCADO          # su worker lo descubre en la siguiente renovación
    assert {(b["attempt_id"], b["batch_idx"]) for b in state.batches(JID)} == {("a2", k) for k in range(1, 5)}
    discarded = [b for b in state.batches(JID, include_discarded=True) if b["estado"] == C.BATCH_DISCARDED]
    assert {(b["attempt_id"], b["batch_idx"]) for b in discarded} == {("a1", 1), ("a1", 2)}    # se conservan


def test_partition_chains_are_never_mixed_even_when_both_progress():
    state = build(*partitioned_job(a_batches=3, b_batches=3))
    owners = {b["attempt_id"] for b in state.batches(JID)}
    assert len(owners) == 1                                             # una cadena completa, no 1-2 de una y 3 de otra


def test_partition_equal_progress_prefers_the_attempt_that_is_not_revoked():
    state = build(*partitioned_job(a_batches=2, b_batches=2, a_revoked=True))
    assert state.job(JID)["attempt_vigente"] == "a2"
    state = build(*partitioned_job(a_batches=2, b_batches=2, b_revoked=True))
    assert state.job(JID)["attempt_vigente"] == "a1"


def test_partition_where_the_winner_is_revoked_leaves_the_job_pending_after_its_chain():
    state = build(*partitioned_job(a_batches=1, b_batches=3, b_revoked=True))
    v = state.job(JID)
    assert (v["estado"], v["attempt_vigente"], v["last_confirmed_batch"]) == (C.PENDIENTE, None, 3)
    (p,) = state.pending_jobs()
    assert p["next_batch"] == 4 and p["base"]["attempt_id"] == "a2"


def test_an_attempt_whose_base_has_not_arrived_cannot_win_yet_and_wins_when_it_does():
    n = SimNode()
    created, a1 = n.create(W.JOB_CREATED, job(total=9)), n.create(W.JOB_ASSIGNED, assign("a1"))
    b1, b2 = n.create(W.BATCH_CONFIRMED, batch("a1", 1)), n.create(W.BATCH_CONFIRMED, batch("a1", 2))
    a2 = n.create(W.JOB_ASSIGNED, assign("a2", base=("a1", 2)))
    b3 = n.create(W.BATCH_CONFIRMED, batch("a2", 3))
    state = build(created, a2, b3)                                       # a1 y sus batches aún no han llegado
    assert state.job(JID)["attempt_vigente"] is None and state.job(JID)["last_confirmed_batch"] == 0
    state.apply(a1)
    state.apply(b1)                                                      # a1 conocido, pero a2 necesita el batch 2
    v = state.job(JID)
    assert (v["attempt_vigente"], v["last_confirmed_batch"]) == ("a1", 1)
    state.apply(b2)
    v = state.job(JID)
    assert (v["attempt_vigente"], v["last_confirmed_batch"]) == ("a2", 3)


def test_cancel_and_completion_in_different_partitions_keep_the_trained_model():
    root = SimNode("db-0")
    base = [root.create(W.DATASET_CREATED, dataset()), root.create(W.JOB_CREATED, job(total=1)),
            root.create(W.JOB_ASSIGNED, assign("a1")), root.create(W.BATCH_CONFIRMED, batch("a1", 1))]
    left, right = SimNode("db-1"), SimNode("db-2")
    left.receive(*base)
    right.receive(*base)
    cancel = [left.create(W.ATTEMPT_REVOKED, revoke("a1", C.CANCEL)), left.create(W.JOB_CANCELLED, {"job_id": JID, "at": 5})]
    done = [right.create(W.JOB_COMPLETED, complete("a1"))]
    for order in (base + cancel + done, base + done + cancel):
        v = build(*order).job(JID)
        assert (v["estado"], v["model_id"]) == (C.COMPLETADO, MID)
    only_cancel = build(*(base + cancel)).job(JID)
    assert (only_cancel["estado"], only_cancel["completed_at"]) == (C.CANCELADO, 5)
    assert only_cancel["attempts"][0]["revoke_reason"] == C.CANCEL and only_cancel["model_id"] is None


def test_failed_beats_cancelled_but_not_completed():
    n = SimNode()
    es = [n.create(W.JOB_CREATED, job()), n.create(W.JOB_CANCELLED, {"job_id": JID, "at": 1}),
          n.create(W.JOB_FAILED, {"job_id": JID, "at": 2})]
    assert build(*es).job(JID)["estado"] == C.FALLIDO and build(*es).job(JID)["completed_at"] == 2


def test_a_batch_after_a_causally_earlier_revocation_is_ignored_but_a_concurrent_one_is_kept():
    n, other = SimNode("db-1"), SimNode("db-2")
    es = [n.create(W.JOB_CREATED, job(total=5)), n.create(W.JOB_ASSIGNED, assign("a1")),
          n.create(W.BATCH_CONFIRMED, batch("a1", 1))]
    other.receive(*es)
    revoked = n.create(W.ATTEMPT_REVOKED, revoke("a1", C.WORKER_LOST))
    concurrent = other.create(W.BATCH_CONFIRMED, batch("a1", 2))        # el otro coordinador no vio la revocación
    n.receive(concurrent)
    after = n.create(W.BATCH_CONFIRMED, batch("a1", 3))                 # este sí la conocía: la revocación es anterior
    state = build(*es, revoked, concurrent, after)
    assert [b["batch_idx"] for b in state.batches(JID, include_discarded=True)] == [1, 2]
    assert state.job(JID)["last_confirmed_batch"] == 2


def test_duplicate_batch_from_two_coordinators_counts_once_and_deterministically():
    n, other = SimNode("db-1"), SimNode("db-2")
    es = [n.create(W.JOB_CREATED, job()), n.create(W.JOB_ASSIGNED, assign("a1"))]
    other.receive(*es)
    first = n.create(W.BATCH_CONFIRMED, batch("a1", 1, sha="1" * 64))
    second = other.create(W.BATCH_CONFIRMED, batch("a1", 1, sha="2" * 64))
    for order in ((first, second), (second, first)):
        state = build(*es, *order)
        (row,) = state.batches(JID)
        assert row["checkpoint_sha256"] == "1" * 64                      # prevalece la de menor (peso, entry_id)


# ------------------------------------------------------------------------------------------ llegadas tardías
def test_entries_that_arrive_before_their_job_wait_and_resolve_later():
    n = SimNode()
    created = n.create(W.JOB_CREATED, job())
    rest = [n.create(W.JOB_ASSIGNED, assign("a1")), n.create(W.BATCH_CONFIRMED, batch("a1", 1)),
            n.create(W.BATCH_CONFIRMED, batch("a1", 2))]
    state = build(*rest)
    assert state.job(JID) is None and state.jobs(CLIENT) == [] and state.attempt("a1") is None
    assert state.batches(JID) == [] and len(state) == 3
    state.apply(created)
    v = state.job(JID)
    assert (v["estado"], v["attempt_vigente"], v["last_confirmed_batch"]) == (C.EN_EJECUCION, "a1", 2)


def test_completion_before_everything_else_gives_the_same_final_state():
    _, es = lifecycle()
    forward, backward = build(*es), build(*reversed(es))
    assert forward.snapshot() == backward.snapshot()
    assert backward.job(JID)["estado"] == C.COMPLETADO


# ------------------------------------------------------------------------------------------ altas conflictivas
def test_same_dataset_id_with_different_content_keeps_the_lowest_entry_and_marks_the_other():
    a, b = SimNode("db-1"), SimNode("db-2")
    ea = a.create(W.DATASET_CREATED, dataset("ds-1", sha="1" * 64))
    eb = b.create(W.DATASET_CREATED, dataset("ds-1", sha="2" * 64))
    for order in ((ea, eb), (eb, ea)):
        state = build(*order)
        assert state.dataset(CLIENT, "ds-1")["sha256"] == "1" * 64
        assert state.conflicting_entries() == {eb.entry_id}
    assert build(ea, eb).datasets(CLIENT) == [{"dataset_id": "ds-1", "name": "iris", "sha256": "1" * 64, "size": 100}]


def test_the_causally_earlier_entry_wins_even_when_its_entry_id_is_higher():
    first_node, second_node = SimNode("db-2"), SimNode("db-1")
    early = first_node.create(W.DATASET_CREATED, dataset("ds-1", sha="1" * 64))
    second_node.receive(early)
    late = second_node.create(W.DATASET_CREATED, dataset("ds-1", sha="2" * 64))    # ve a `early`: peso mayor
    assert late.entry_id < early.entry_id
    for order in ((early, late), (late, early)):
        state = build(*order)
        assert state.dataset(CLIENT, "ds-1")["sha256"] == "1" * 64
        assert state.conflicting_entries() == {late.entry_id}


def test_a_lower_entry_arriving_late_takes_over_and_the_old_winner_becomes_the_conflict():
    a, b = SimNode("db-1"), SimNode("db-2")
    ea = a.create(W.JOB_CREATED, job(total=3))
    eb = b.create(W.JOB_CREATED, job(total=9))
    state = build(eb)
    assert state.job(JID)["total_batches"] == 9 and state.conflicting_entries() == set()
    state.apply(ea)
    assert state.job(JID)["total_batches"] == 3 and state.conflicting_entries() == {eb.entry_id}


def test_retried_dataset_with_identical_content_is_not_a_conflict():
    a, b = SimNode("db-1"), SimNode("db-2")
    ea = a.create(W.DATASET_CREATED, dataset("ds-1", **{"at": 1}))
    eb = b.create(W.DATASET_CREATED, dataset("ds-1", **{"at": 2}))
    state = build(eb, ea)
    assert state.conflicting_entries() == set() and len(state.datasets(CLIENT)) == 1
    assert state.request_entry("ds-1") == ea.entry_id


def test_retried_creation_with_identical_content_is_not_a_conflict():
    a, b = SimNode("db-1"), SimNode("db-2")
    ea = a.create(W.JOB_CREATED, job(**{"at": 111}))
    eb = b.create(W.JOB_CREATED, job(**{"at": 222}))                     # mismo job, otro instante informativo
    state = build(ea, eb)
    assert state.conflicting_entries() == set() and len(state.jobs(CLIENT)) == 1
    assert state.request_entry(JID) == ea.entry_id


# ------------------------------------------------------------------------------------------ modelos y versiones
def test_two_completions_keep_one_canonical_version_and_orphan_the_other_without_losing_it():
    root = SimNode("db-0")
    base = [root.create(W.DATASET_CREATED, dataset()), root.create(W.JOB_CREATED, job(total=1))]
    left, right = SimNode("db-1"), SimNode("db-2")
    left.receive(*base)
    right.receive(*base)
    es = list(base)
    es += [left.create(W.JOB_ASSIGNED, assign("a1")), left.create(W.BATCH_CONFIRMED, batch("a1", 1)),
           left.create(W.JOB_COMPLETED, complete("a1", sha="1" * 64))]
    es += [right.create(W.JOB_ASSIGNED, assign("a2")), right.create(W.BATCH_CONFIRMED, batch("a2", 1)),
           right.create(W.JOB_COMPLETED, complete("a2", sha="2" * 64))]
    state = build(*es)
    versions = state.model_versions(MID)
    assert sorted(v["version_id"] for v in versions) == ["a1", "a2"] and {v["sha256"] for v in versions} == {"1" * 64, "2" * 64}
    canonical = [v for v in versions if v["canonical"]]
    assert len(canonical) == 1 and canonical[0]["estado"] == C.VERSION_ENTRENADO
    (orphan,) = [v for v in versions if not v["canonical"]]
    assert orphan["estado"] == C.VERSION_ORPHANED
    assert state.job(JID)["canonical_version_id"] == canonical[0]["version_id"]
    assert state.model(MID)["versions"] == 2 and state.model(MID)["canonical_version_id"] == canonical[0]["version_id"]
    # Borrar la canónica promueve a la otra.
    state.apply(left.create(W.MODEL_VERSION_DELETED, delete_version(canonical[0]["version_id"])))
    (left_over,) = state.model_versions(MID)
    assert left_over["version_id"] == orphan["version_id"] and left_over["canonical"] and left_over["estado"] == C.VERSION_ENTRENADO
    assert state.job(JID)["canonical_version_id"] == orphan["version_id"]


def test_deleting_the_only_version_removes_the_model_but_not_the_completed_job():
    _, es = lifecycle()
    state = build(*es)
    state.apply(SimNode("db-9").create(W.MODEL_VERSION_DELETED, delete_version("a1", key="del-1")))
    assert state.model(MID) is None and state.model_versions(MID) == [] and state.models(CLIENT) == []
    v = state.job(JID)
    assert (v["estado"], v["model_id"], v["canonical_version_id"], v["model_version"]) == (C.COMPLETADO, MID, None, None)
    assert state.request_entry("del-1") is not None


def test_a_deletion_that_arrives_before_the_model_applies_once_the_model_arrives():
    n, other = SimNode("db-1"), SimNode("db-2")
    _, es = lifecycle(n)
    deletion = other.create(W.MODEL_VERSION_DELETED, delete_version("a1"))
    early, late = build(deletion, *es), build(*es, deletion)
    assert early.model(MID) is None and late.model(MID) is None
    assert early.snapshot() == late.snapshot()


def test_a_deletion_by_another_client_has_no_effect():
    _, es = lifecycle()
    state = build(*es, SimNode("db-9").create(W.MODEL_VERSION_DELETED, delete_version("a1", client=OTHER_CLIENT)))
    assert state.model(MID) is not None


def test_models_are_listed_in_the_order_they_were_created_and_jobs_in_the_order_of_their_creation():
    n = SimNode()
    es = [n.create(W.DATASET_CREATED, dataset())]
    for i in (1, 2, 3):
        es += [n.create(W.JOB_CREATED, job(f"j{i}", total=1)), n.create(W.JOB_ASSIGNED, assign(f"a{i}", jid=f"j{i}")),
               n.create(W.BATCH_CONFIRMED, batch(f"a{i}", 1, jid=f"j{i}"))]
    for i in (2, 1, 3):                                                  # los jobs terminan en otro orden
        es.append(n.create(W.JOB_COMPLETED, complete(f"a{i}", jid=f"j{i}")))
    for order in (es, es[::-1]):
        state = build(*order)
        assert [m["job_id"] for m in state.models(CLIENT)] == ["j2", "j1", "j3"]
        assert [j["job_id"] for j in state.jobs(CLIENT)] == ["j1", "j2", "j3"]


# ------------------------------------------------------------------------------------------ membership, gaps, gc
def test_membership_only_moves_forward_and_replaces_old_incarnations():
    n = SimNode("db-1")
    state = build(n.create(W.MEMBERSHIP_CHANGED, member("db-2", "x1", "JOINING", "10.0.0.2:8080")),
                  n.create(W.MEMBERSHIP_CHANGED, member("db-2", "x1", "ACTIVE")))
    assert state.membership()["db-2"] == {"node_id": "db-2", "incarnation": "x1", "status": "ACTIVE",
                                          "address": "10.0.0.2:8080", "incarnations": {"x1": "ACTIVE"}}
    state.apply(n.create(W.MEMBERSHIP_CHANGED, member("db-2", "x1", "JOINING")))       # un estado atrasado no revierte
    assert state.membership()["db-2"]["status"] == "ACTIVE"
    state.apply(n.create(W.MEMBERSHIP_CHANGED, member("db-2", "x2", "JOINING", "10.0.0.9:8080")))
    m = state.membership()["db-2"]
    assert (m["incarnation"], m["status"], m["address"]) == ("x2", "JOINING", "10.0.0.9:8080")
    assert m["incarnations"] == {"x1": "REMOVED", "x2": "JOINING"}
    assert set(state.membership()) == {"db-2"}


def test_gap_ranges_are_unioned_and_artifact_gc_accumulates():
    n = SimNode()
    gap = lambda a, b: n.create(W.GAP_CLOSED, {"leader_id": "db-3", "incarnation": "i", "from_counter": a, "to_counter": b})
    state = build(gap(10, 12), gap(1, 3), gap(4, 6), gap(5, 5), n.create(W.GAP_CLOSED, {
        "leader_id": "db-4", "incarnation": "j", "from_counter": 7, "to_counter": 7}))
    assert state.gaps_closed() == {("db-3", "i"): [(1, 6), (10, 12)], ("db-4", "j"): [(7, 7)]}
    state.apply(n.create(W.ARTIFACT_GC, {"sha256": ["a" * 64, "b" * 64]}))
    state.apply(n.create(W.ARTIFACT_GC, {"sha256": ["b" * 64, "c" * 64]}))
    assert state.gc_authorized() == {"a" * 64, "b" * 64, "c" * 64}


# ------------------------------------------------------------------------------------------ entradas mal formadas
BAD = [
    (W.DATASET_CREATED, {}), (W.DATASET_CREATED, {**dataset(), "size": "grande"}),
    (W.JOB_CREATED, {**job(), "hyperparams": []}), (W.JOB_CREATED, {k: v for k, v in job().items() if k != "client_id"}),
    (W.JOB_ASSIGNED, {**assign("a1"), "base": ["a0"]}), (W.JOB_ASSIGNED, {**assign("a1"), "lease_duration_ms": -1}),
    (W.BATCH_CONFIRMED, {**batch("a1", 0)}), (W.BATCH_CONFIRMED, {**batch("a1", 1), "metrics": "x"}),
    (W.ATTEMPT_REVOKED, {"job_id": JID}), (W.JOB_COMPLETED, {**complete("a1"), "model_sha256": 5}),
    (W.JOB_FAILED, {"job_id": ""}), (W.MEMBERSHIP_CHANGED, member("n", "i", "HALF_ALIVE")),
    (W.GAP_CLOSED, {"leader_id": "a", "incarnation": "i", "from_counter": 9, "to_counter": 3}),
    (W.ARTIFACT_GC, {"sha256": "no-es-lista"}), (W.MODEL_VERSION_DELETED, {"model_id": MID}),
    (W.JOB_CANCELLED, {"job_id": JID, "at": "ayer"}),
]


@pytest.mark.parametrize("op,payload", BAD)
def test_malformed_entries_are_kept_but_have_no_effect_and_never_raise(op, payload):
    n = SimNode()
    _, good = lifecycle(n)
    bad = n.create(op, payload)
    state = build(*good)
    before = state.snapshot()
    before.pop("invalid")
    assert state.apply(bad) == set()
    after = state.snapshot()
    assert after.pop("invalid") == [list(bad.entry_id)] and after == before
    assert state.invalid_entries() == {bad.entry_id} and len(state) == len(good) + 1


# ------------------------------------------------------------------------------------------ propiedades
def snapshot_of(entries, chunk=None):
    state = DerivedState()
    if chunk is None:
        for e in entries:
            state.apply(e)
    else:
        for i in range(0, len(entries), chunk):
            state.apply_many(entries[i:i + chunk])
    return state.snapshot()


def crowded_world():
    """Un escenario con particiones, revocaciones, dos finalizaciones, borrados, membership y entradas inválidas."""
    es = list(partitioned_job(a_batches=2, b_batches=3))
    root = SimNode("db-0")
    root.receive(*es)
    left, right = SimNode("db-1"), SimNode("db-2")
    left.receive(*es)
    right.receive(*es)
    es.append(left.create(W.ATTEMPT_REVOKED, revoke("a1", C.WORKER_LOST)))
    es.append(left.create(W.JOB_ASSIGNED, assign("a3", base=("a1", 2))))
    es += [left.create(W.BATCH_CONFIRMED, batch("a3", k)) for k in (3, 4, 5, 6)]
    es.append(left.create(W.JOB_COMPLETED, complete("a3")))
    es += [right.create(W.BATCH_CONFIRMED, batch("a2", k)) for k in (4, 5, 6)]
    es.append(right.create(W.JOB_COMPLETED, complete("a2")))
    es.append(right.create(W.JOB_CANCELLED, {"job_id": JID, "at": 1}))
    es.append(right.create(W.MODEL_VERSION_DELETED, delete_version("a2")))
    es.append(left.create(W.DATASET_CREATED, dataset("ds-1", sha="9" * 64)))          # conflicto con el del inicio
    es += [left.create(W.MEMBERSHIP_CHANGED, member("db-2", "x1", s)) for s in ("JOINING", "ACTIVE", "LEAVING")]
    es.append(right.create(W.MEMBERSHIP_CHANGED, member("db-2", "x2", "JOINING", "h:1")))
    es.append(right.create(W.GAP_CLOSED, {"leader_id": "db-9", "incarnation": "z", "from_counter": 1, "to_counter": 4}))
    es.append(right.create(W.JOB_FAILED, {"job_id": "job-sin-alta"}))
    es.append(right.create(W.BATCH_CONFIRMED, {"job_id": JID, "oops": True}))
    return es


def test_any_order_of_the_same_entries_gives_exactly_the_same_tables():
    entries = crowded_world()
    reference = snapshot_of(entries)
    assert reference["jobs"][JID]["view"]["estado"] == C.COMPLETADO            # el escenario hace algo interesante
    assert len(reference["models"][MID]["versions"]) >= 1 and reference["conflicts"] and reference["invalid"]
    rnd = random.Random(2024)
    for _ in range(150):
        shuffled = entries[:]
        rnd.shuffle(shuffled)
        assert snapshot_of(shuffled) == reference


def test_applying_in_batches_gives_the_same_tables_as_one_by_one():
    entries = crowded_world()
    reference = snapshot_of(entries)
    rnd = random.Random(7)
    for chunk in (1, 2, 3, 5, 11, len(entries)):
        shuffled = entries[:]
        rnd.shuffle(shuffled)
        assert snapshot_of(shuffled, chunk) == reference


def test_receiving_every_entry_twice_changes_nothing():
    entries = crowded_world()
    reference = snapshot_of(entries)
    state = DerivedState()
    for e in entries + entries:
        state.apply(e)
    assert state.snapshot() == reference and len(state) == len(entries)


def test_two_replicas_that_exchange_what_they_miss_converge():
    entries = crowded_world()
    rnd = random.Random(11)
    a, b = DerivedState(), DerivedState()
    left = [e for e in entries if rnd.random() < .6]
    right = [e for e in entries if rnd.random() < .6]
    for e in left:
        a.apply(e)
    for e in right:
        b.apply(e)
    assert {e.entry_id for e in left} != {e.entry_id for e in right}
    for e in right:
        a.apply(e)
    for e in left:
        b.apply(e)
    assert a.snapshot() == b.snapshot()
    for e in entries:                                                       # y con lo que ninguno tenía
        a.apply(e)
        b.apply(e)
    assert a.snapshot() == b.snapshot() == snapshot_of(entries)


TERMINAL_RANK = {None: -1, C.CANCELADO: 0, C.FALLIDO: 1, C.COMPLETADO: 2}


def test_terminal_states_never_move_backwards_whatever_the_arrival_order():
    entries = crowded_world()
    rnd = random.Random(5)
    for _ in range(40):
        shuffled = entries[:]
        rnd.shuffle(shuffled)
        state, best = DerivedState(), {}
        for e in shuffled:
            state.apply(e)
            for jid in ("job-1",):
                v = state.job(jid)
                if v is None:
                    continue
                rank = TERMINAL_RANK[v["estado"] if v["estado"] in C.TERMINAL_STATES else None]
                assert rank >= best.get(jid, -1)
                best[jid] = rank


# ------------------------------------------------------------------------------------------ fuzz
def random_world(rnd):
    nodes = [SimNode(f"db-{i}") for i in range(rnd.randint(1, 3))]
    entries, jobs, attempts, next_k = [], [], {}, {}
    clients = [CLIENT, OTHER_CLIENT]
    for step in range(rnd.randint(12, 45)):
        n = rnd.choice(nodes)
        kind = rnd.choices(["dataset", "job", "assign", "batch", "revoke", "complete", "cancel", "fail", "member",
                            "gap", "delete", "junk"], [2, 3, 5, 9, 3, 2, 1, 1, 2, 1, 1, 1])[0]
        jid = rnd.choice(jobs) if jobs else "job-0"
        known = attempts.get(jid, [])
        if kind == "dataset":
            e = n.create(W.DATASET_CREATED, dataset(f"ds-{rnd.randint(1, 2)}", client=rnd.choice(clients),
                                                    sha=rnd.choice("123") * 64))
        elif kind == "job":
            new = f"job-{len(jobs)}"
            jobs.append(new)
            e = n.create(W.JOB_CREATED, job(new, client=CLIENT, total=rnd.randint(1, 6)))
        elif kind == "assign":
            aid = f"a{rnd.randint(0, 9)}{rnd.randint(0, 9)}"
            known.append(aid)
            attempts[jid] = known
            base = (rnd.choice(known), rnd.randint(0, 4)) if known and rnd.random() < .5 else None
            next_k[(jid, aid)] = (base[1] if base else 0) + 1
            e = n.create(W.JOB_ASSIGNED, assign(aid, jid, base=base))
        elif kind == "batch":
            aid = rnd.choice(known or ["a00"])
            k = next_k.get((jid, aid), 1) if rnd.random() < .85 else rnd.randint(1, 6)
            next_k[(jid, aid)] = k + 1
            e = n.create(W.BATCH_CONFIRMED, batch(aid, k, jid))
        elif kind == "revoke":
            e = n.create(W.ATTEMPT_REVOKED, revoke(rnd.choice(known or ["a00"]), rnd.choice(C.REVOKE_REASONS), jid))
        elif kind == "complete":
            e = n.create(W.JOB_COMPLETED, complete(rnd.choice(known or ["a00"]), jid, sha=rnd.choice("45") * 64))
        elif kind == "cancel":
            e = n.create(W.JOB_CANCELLED, {"job_id": jid, "at": step})
        elif kind == "fail":
            e = n.create(W.JOB_FAILED, {"job_id": jid, "at": step})
        elif kind == "member":
            e = n.create(W.MEMBERSHIP_CHANGED, member(f"db-{rnd.randint(0, 3)}", rnd.choice(["i1", "i2"]),
                                                      rnd.choice(["JOINING", "ACTIVE", "LEAVING", "REMOVED"]),
                                                      rnd.choice([None, "h:1", "h:2"])))
        elif kind == "gap":
            lo = rnd.randint(1, 8)
            e = n.create(W.GAP_CLOSED, {"leader_id": "db-x", "incarnation": "i", "from_counter": lo,
                                        "to_counter": lo + rnd.randint(0, 3)})
        elif kind == "delete":
            e = n.create(W.MODEL_VERSION_DELETED, delete_version(rnd.choice(known or ["a00"]), jid, rnd.choice(clients)))
        else:
            e = n.create(rnd.choice(list(W.OPS)), {"basura": rnd.random()})
        entries.append(e)
        if rnd.random() < .35:                                              # a veces los nodos se ven
            for m in nodes:
                m.receive(*entries)
    return entries


def check_invariants(snap):
    for jid, j in snap["jobs"].items():
        v = j["view"]
        active = [a for a in v["attempts"] if a["estado"] == C.ATTEMPT_ACTIVO]
        assert len(active) <= 1 and (active[0]["attempt_id"] if active else None) == v["attempt_vigente"]
        assert (v["estado"] == C.EN_EJECUCION) == (v["attempt_vigente"] is not None)
        canonical = [b for b in j["batches"] if b["estado"] == C.BATCH_CONFIRMED]
        assert [b["batch_idx"] for b in canonical] == list(range(1, v["last_confirmed_batch"] + 1))
        assert j["next_batch"] == v["last_confirmed_batch"] + 1
        assert v["completed_at"] is None or v["estado"] in C.TERMINAL_STATES
    for mid, m in snap["models"].items():
        assert sum(1 for x in m["versions"] if x["canonical"]) == 1
        assert m["summary"]["canonical_version_id"] in {x["version_id"] for x in m["versions"]}
        assert m["summary"]["versions"] == len(m["versions"])
        assert all(x["estado"] == (C.VERSION_ENTRENADO if x["canonical"] else C.VERSION_ORPHANED) for x in m["versions"])


@pytest.mark.parametrize("seed", range(60))
def test_fuzz_order_independence_and_invariants(seed):
    rnd = random.Random(seed)
    entries = random_world(rnd)
    reference = snapshot_of(entries)
    check_invariants(reference)
    for _ in range(6):
        shuffled = entries[:]
        rnd.shuffle(shuffled)
        snap = snapshot_of(shuffled, chunk=rnd.choice([None, 1, 4]))
        assert snap == reference


# ------------------------------------------------------------------------------------------ con el WAL en disco
def test_replaying_the_wal_from_disk_rebuilds_exactly_the_same_state(tmp_path):
    entries = crowded_world()
    store = WALStore(tmp_path / "wal.csv")
    for e in entries:
        store.append(e)
    live = snapshot_of(entries)
    store.close()
    reopened = WALStore(tmp_path / "wal.csv")
    replayed = DerivedState()
    replayed.apply_many(reopened.load())
    assert replayed.snapshot() == live
    rnd = random.Random(1)
    on_disk = reopened.load()
    rnd.shuffle(on_disk)
    other = DerivedState()
    other.apply_many(on_disk)
    assert other.snapshot() == live


def test_entries_received_over_the_network_form_give_the_same_state():
    entries = crowded_world()
    via_wire = [WALEntry.from_dict(e.to_dict()) for e in entries if e.op in W.OPS]
    assert snapshot_of(via_wire) == snapshot_of(entries)


def test_returned_views_are_copies():
    _, es = lifecycle()
    state = build(*es)
    state.job(JID)["estado"] = "HACKED"
    state.job(JID)["attempts"].clear()
    state.model_versions(MID)[0]["sha256"] = "x"
    state.pending_jobs().append(1)
    assert state.job(JID)["estado"] == C.COMPLETADO and state.job(JID)["attempts"]
    assert state.model_versions(MID)[0]["sha256"] != "x"


def test_the_fuzz_worlds_cover_the_interesting_cases():
    seen = {"progress": 0, "merge": 0, "discarded": 0, "multi_version": 0, "conflicts": 0, "invalid": 0,
            "completed": 0, "pending_with_base": 0}
    for seed in range(150):
        snap = snapshot_of(random_world(random.Random(seed)))
        for j in snap["jobs"].values():
            v = j["view"]
            seen["progress"] += v["last_confirmed_batch"] > 0
            seen["merge"] += any(a["revoke_reason"] == REVOKED_BY_MERGE for a in v["attempts"])
            seen["discarded"] += any(b["estado"] == C.BATCH_DISCARDED for b in j["batches"])
            seen["completed"] += v["estado"] == C.COMPLETADO
            seen["pending_with_base"] += v["estado"] == C.PENDIENTE and j["base"] is not None
        seen["multi_version"] += any(len(m["versions"]) > 1 for m in snap["models"].values())
        seen["conflicts"] += bool(snap["conflicts"])
        seen["invalid"] += bool(snap["invalid"])
    assert all(count >= 5 for count in seen.values()), seen


# ------------------------------------------------------------------------------------------ retroceso por checkpoint perdido
def _lost_scenario():
    """a1 confirmó 1..3; el CA descubre que el checkpoint 3 ya no está y escribe lost_batch=3; después a2 continúa
    desde el batch 2 de a1. Devuelve (entradas, el nodo que las escribió)."""
    n = SimNode()
    es = [n.create(W.JOB_CREATED, job(total=6)), n.create(W.JOB_ASSIGNED, assign("a1")),
          n.create(W.BATCH_CONFIRMED, batch("a1", 1)), n.create(W.BATCH_CONFIRMED, batch("a1", 2)),
          n.create(W.BATCH_CONFIRMED, batch("a1", 3)),
          n.create(W.ATTEMPT_REVOKED, revoke("a1", C.WORKER_ERROR))]
    es.append(n.create(W.ATTEMPT_REVOKED, revoke("a1", C.ARTIFACT_UNAVAILABLE, lost_batch=3)))
    es += [n.create(W.JOB_ASSIGNED, assign("a2", base=("a1", 2))), n.create(W.BATCH_CONFIRMED, batch("a2", 3))]
    return es, n


def test_a_lost_checkpoint_invalidates_that_batch_and_the_later_ones_known_to_the_coordinator():
    es, _ = _lost_scenario()
    state = build(*es)
    assert sorted((b["attempt_id"], b["batch_idx"]) for b in state.batches(JID, include_discarded=True)) == [
        ("a1", 1), ("a1", 2), ("a2", 3)]
    assert [(b["attempt_id"], b["batch_idx"]) for b in state.batches(JID)] == [("a1", 1), ("a1", 2), ("a2", 3)]
    assert state.job(JID)["last_confirmed_batch"] == 3 and state.job(JID)["attempt_vigente"] == "a2"


def test_after_a_lost_checkpoint_the_pending_job_continues_from_the_previous_one():
    es, _ = _lost_scenario()
    pending = build(*es[:7]).pending_jobs()
    (j,) = pending
    assert j["next_batch"] == 3 and j["base"] == {"attempt_id": "a1", "batch_idx": 2,
                                                  "checkpoint_sha256": "a1-2".ljust(64, "0")}


def test_the_retreat_gives_the_same_state_in_any_arrival_order():
    es, _ = _lost_scenario()
    reference = build(*es).snapshot()
    rng = random.Random(7)
    for _ in range(40):
        shuffled = list(es)
        rng.shuffle(shuffled)
        assert build(*shuffled).snapshot() == reference


def test_a_batch_of_the_same_attempt_that_the_coordinator_did_not_know_about_survives_the_retreat():
    n, other = SimNode("db-1"), SimNode("db-2")
    es = [n.create(W.JOB_CREATED, job(total=6)), n.create(W.JOB_ASSIGNED, assign("a1")),
          n.create(W.BATCH_CONFIRMED, batch("a1", 1))]
    other.receive(*es)
    lost = n.create(W.ATTEMPT_REVOKED, revoke("a1", C.ARTIFACT_UNAVAILABLE, lost_batch=1))
    unseen = other.create(W.BATCH_CONFIRMED, batch("a1", 2))             # concurrente con la pérdida
    state = build(*es, lost, unseen)
    assert [b["batch_idx"] for b in state.batches(JID, include_discarded=True)] == [2]


def test_a_retreat_only_covers_indices_from_lost_batch_upwards():
    es, _ = _lost_scenario()
    kept = [b["batch_idx"] for b in build(*es).batches(JID, include_discarded=True) if b["attempt_id"] == "a1"]
    assert kept == [1, 2]


def test_a_lost_checkpoint_revocation_does_not_spend_the_retry_budget():
    es, _ = _lost_scenario()
    j = build(*es).job(JID)
    assert (j["attempts_count"], j["lost_count"], j["unstarted_count"]) == (1, 0, 0)
    n = SimNode()
    only_lost = [n.create(W.JOB_CREATED, job()), n.create(W.JOB_ASSIGNED, assign("a1")),
                 n.create(W.BATCH_CONFIRMED, batch("a1", 1)),
                 n.create(W.ATTEMPT_REVOKED, revoke("a1", C.ARTIFACT_UNAVAILABLE, lost_batch=1))]
    j = build(*only_lost).job(JID)
    assert (j["attempts_count"], j["lost_count"], j["unstarted_count"]) == (0, 0, 0)
    assert j["attempts"][0]["revoke_reason"] == C.ARTIFACT_UNAVAILABLE


def test_an_ordinary_artifact_unavailable_revocation_still_counts_once():
    n = SimNode()
    es = [n.create(W.JOB_CREATED, job()), n.create(W.JOB_ASSIGNED, assign("a1")),
          n.create(W.ATTEMPT_REVOKED, revoke("a1", C.ARTIFACT_UNAVAILABLE))]
    assert build(*es).job(JID)["unstarted_count"] == 1


@pytest.mark.parametrize("extra,valid", [
    ({"reason": C.ARTIFACT_UNAVAILABLE, "lost_batch": 2}, True),
    ({"reason": C.ARTIFACT_UNAVAILABLE, "lost_batch": None}, True),
    ({"reason": C.ARTIFACT_UNAVAILABLE, "lost_batch": 0}, False),
    ({"reason": C.ARTIFACT_UNAVAILABLE, "lost_batch": True}, False),
    ({"reason": C.ARTIFACT_UNAVAILABLE, "lost_batch": "2"}, False),
    ({"reason": C.WORKER_LOST, "lost_batch": 2}, False),
    ({"reason": C.CANCEL, "lost_batch": 1}, False),
])
def test_lost_batch_is_only_valid_with_artifact_unavailable_and_a_positive_index(extra, valid):
    payload = {"job_id": JID, "attempt_id": "a1", **extra}
    assert (payload_error(W.ATTEMPT_REVOKED, payload) is None) is valid


def test_lost_batch_on_another_op_is_invalid():
    assert payload_error(W.JOB_FAILED, {"job_id": JID, "lost_batch": 1}) is not None


def test_when_an_attempt_has_several_ordinary_revocations_the_earliest_one_is_the_one_that_counts():
    n = SimNode()
    es = [n.create(W.JOB_CREATED, job()), n.create(W.JOB_ASSIGNED, assign("a1")),
          n.create(W.ATTEMPT_REVOKED, revoke("a1", C.WORKER_ERROR)),
          n.create(W.ATTEMPT_REVOKED, revoke("a1", C.WORKER_LOST)),
          n.create(W.ATTEMPT_REVOKED, revoke("a1", C.ARTIFACT_UNAVAILABLE, lost_batch=1))]
    j = build(*es).job(JID)
    assert (j["attempts_count"], j["lost_count"], j["unstarted_count"]) == (1, 0, 0)
    assert j["attempts"][0]["revoke_reason"] == C.WORKER_ERROR


# ----------------------------------------------------------------------------------------------- batch()
def _job_with_two_chains():
    """a1 confirma 1..3 y cae; a2 parte de (a1, 2) y confirma 3..4: el 3 de a1 queda descartado."""
    n = SimNode("db-1")
    st = DerivedState()
    for op, payload in [(W.DATASET_CREATED, dataset()), (W.JOB_CREATED, job(total=5)),
                        (W.JOB_ASSIGNED, assign("a1")), *[(W.BATCH_CONFIRMED, batch("a1", k)) for k in (1, 2, 3)],
                        (W.ATTEMPT_REVOKED, revoke("a1")), (W.JOB_ASSIGNED, assign("a2", base=("a1", 2))),
                        *[(W.BATCH_CONFIRMED, batch("a2", k)) for k in (3, 4)]]:
        st.apply(n.create(op, payload))
    return st


def test_batch_returns_the_canonical_row_and_agrees_with_batches():
    st = _job_with_two_chains()
    assert len(st.batches("job-1", include_discarded=True)) == 5
    assert [st.batch("job-1", k) for k in (1, 2, 3, 4)] == st.batches("job-1")
    assert st.batch("job-1", 3)["attempt_id"] == "a2"            # no el batch 3 descartado de a1
    assert st.batch("job-1", 5) is None and st.batch("otro", 1) is None


def test_batch_returns_a_copy():
    st = _job_with_two_chains()
    st.batch("job-1", 1)["metrics"]["n"] = 999
    assert st.batch("job-1", 1)["metrics"]["n"] == 1


def test_batch_copies_a_single_row_however_long_the_job_is(monkeypatch):
    """Se llama en cada checkpoint: copiar el job entero hacía que cada batch costara más que el anterior."""
    import copy as copy_module
    from distriml.db import state as state_module
    st = _job_with_two_chains()
    copied = []

    class Spy:
        @staticmethod
        def deepcopy(value):
            copied.append(value)
            return copy_module.deepcopy(value)
    monkeypatch.setattr(state_module, "copy", Spy)
    st.batch("job-1", 2)
    assert len(copied) == 1 and isinstance(copied[0], dict)
