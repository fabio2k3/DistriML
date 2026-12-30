"""Reglas puras de db/merge.py (DB-3): cadenas, ganador, estado terminal, membership y versiones de modelo."""
import itertools
import random

import pytest

from distriml.common import constants as C
from distriml.db import merge


def att(aid, base=None, base_k=0, revoked=False, batches=None):
    """batches: {k: peso}; también acepta una lista de pesos para los batches 1..n (o desde base_k + 1)."""
    if isinstance(batches, list):
        batches = {base_k + 1 + i: w for i, w in enumerate(batches)}
    return {"attempt_id": aid, "base_attempt": base, "base_batch": base_k, "revoked": revoked,
            "batches": batches or {}}


def by_id(*attempts):
    return {a["attempt_id"]: a for a in attempts}


# ------------------------------------------------------------------------------------------ cadenas
def test_chain_of_a_fresh_attempt_is_its_own_contiguous_batches():
    a = att("a", batches=[1, 2, 3])
    assert merge.chain_of("a", by_id(a)) == [("a", 1), ("a", 2), ("a", 3)]
    assert merge.chain_progress("a", by_id(a)) == 3


def test_chain_stops_at_the_first_gap():
    a = att("a", batches={1: 1, 2: 2, 4: 4})
    assert merge.chain_of("a", by_id(a)) == [("a", 1), ("a", 2)]


def test_chain_of_an_attempt_without_batches_is_empty_not_incomplete():
    assert merge.chain_of("a", by_id(att("a"))) == []
    assert merge.chain_progress("a", by_id(att("a"))) == 0


def test_chain_continues_the_base_up_to_base_batch_only():
    a = att("a", batches=[1, 2, 3, 4, 5])
    b = att("b", base="a", base_k=3, batches=[6, 7])
    assert merge.chain_of("b", by_id(a, b)) == [("a", 1), ("a", 2), ("a", 3), ("b", 4), ("b", 5)]
    # los batches 4 y 5 de a quedan fuera de la cadena de b; los 6 y 7 de b son suyos desde el 4


def test_chain_follows_bases_recursively():
    a = att("a", batches=[1, 2])
    b = att("b", base="a", base_k=2, batches=[3])
    c = att("c", base="b", base_k=3, batches=[4, 5])
    assert merge.chain_of("c", by_id(a, b, c)) == [("a", 1), ("a", 2), ("b", 3), ("c", 4), ("c", 5)]


@pytest.mark.parametrize("attempts,target", [
    ([att("b", base="a", base_k=1)], "b"),                                          # su base no ha llegado
    ([att("a", batches=[1]), att("b", base="a", base_k=3)], "b"),                    # a aún no tiene el batch 3
    ([att("a", base="b", base_k=1), att("b", base="a", base_k=1)], "a"),             # ciclo
    ([att("a", base="a", base_k=1)], "a"),                                           # se tiene a sí mismo de base
    ([att("a", base=None, base_k=2)], "a"),                                          # dice partir de un batch sin base
    ([], "a"),
])
def test_incomplete_information_gives_no_chain(attempts, target):
    assert merge.chain_of(target, by_id(*attempts)) is None
    assert merge.chain_progress(target, by_id(*attempts)) == -1


def test_incomplete_attempt_cannot_win_until_its_base_arrives():
    b = att("b", base="a", base_k=2, batches=[3, 4, 5, 6])
    assert merge.winning_attempt([b]) is None
    a = att("a", batches=[1, 2])
    assert merge.winning_attempt([a, b]) == "b"          # ya llegó: progreso 6 > 2


# ------------------------------------------------------------------------------------------ ganador
def test_progress_beats_everything_else():
    long_revoked = att("a", revoked=True, batches=[1, 2, 3])
    short_alive = att("z", batches=[9, 9])
    assert merge.winning_attempt([short_alive, long_revoked]) == "a"


def test_not_revoked_beats_revoked_at_equal_progress():
    assert merge.winning_attempt([att("z", revoked=True, batches=[9, 9]), att("a", batches=[1, 1])]) == "a"


def test_heavier_last_batch_beats_lighter_at_equal_progress_and_revocation():
    assert merge.winning_attempt([att("z", batches=[1, 5]), att("a", batches=[1, 9])]) == "a"


def test_highest_attempt_id_is_the_last_tiebreak():
    assert merge.winning_attempt([att("a", batches=[1]), att("c", batches=[1]), att("b", batches=[1])]) == "c"


def test_ranking_is_best_first_and_skips_incomplete_attempts():
    a = att("a", batches=[1, 2, 3])
    b = att("b", batches=[1])
    orphan = att("x", base="ghost", base_k=1)
    assert merge.rank_attempts([orphan, b, a]) == ["a", "b"]


def test_a_continuing_attempt_inherits_its_bases_last_weight_when_it_has_no_own_batches():
    a = att("a", batches=[1, 7])
    b = att("b", base="a", base_k=2)                    # sin batches propios: su cadena acaba en a:2 (peso 7)
    c = att("c", batches=[1, 3])                        # mismo progreso y mayor attempt_id, pero último peso 3
    assert merge.chain_of("b", by_id(a, b, c)) == [("a", 1), ("a", 2)]
    assert merge.rank_attempts([c, b, a]) == ["b", "a", "c"]     # 7 > 3 decide antes que el attempt_id


def test_winner_does_not_depend_on_the_order_of_the_input():
    attempts = [att("a", batches=[1, 2]), att("b", revoked=True, batches=[1, 2, 3]),
                att("c", base="a", base_k=2, batches=[4]), att("d", batches=[1, 2, 3, 4]), att("e", base="zz", base_k=1)]
    expected = merge.rank_attempts(attempts)
    for perm in itertools.islice(itertools.permutations(attempts), 120):
        assert merge.rank_attempts(list(perm)) == expected


# ------------------------------------------------------------------------------------------ terminal
@pytest.mark.parametrize("states,expected", [
    ([], None), ([C.PENDIENTE, C.EN_EJECUCION], None), ([C.CANCELADO], C.CANCELADO),
    ([C.CANCELADO, C.FALLIDO], C.FALLIDO), ([C.FALLIDO, C.CANCELADO], C.FALLIDO),
    ([C.CANCELADO, C.COMPLETADO], C.COMPLETADO), ([C.COMPLETADO, C.FALLIDO, C.CANCELADO], C.COMPLETADO),
    ([C.COMPLETADO, C.COMPLETADO], C.COMPLETADO),
])
def test_terminal_state_is_the_maximum_of_cancelled_failed_completed(states, expected):
    assert merge.terminal_state(states) == expected


# ------------------------------------------------------------------------------------------ membership
def row(inc, status, tie, address=None):
    return {"incarnation": inc, "status": status, "address": address, "tie": tie}


def test_status_only_moves_forward():
    rows = [row("i1", "ACTIVE", (3, ("a", "i1", 3))), row("i1", "JOINING", (1, ("a", "i1", 1))),
            row("i1", "LEAVING", (5, ("a", "i1", 5))), row("i1", "ACTIVE", (6, ("a", "i1", 6)))]
    assert merge.merge_membership(rows)["status"] == "LEAVING"


def test_most_recent_incarnation_is_current_and_older_ones_are_removed():
    rows = [row("old", "JOINING", (1, ("x", "o", 1))), row("old", "ACTIVE", (2, ("x", "o", 2))),
            row("new", "JOINING", (10, ("x", "n", 1))), row("new", "ACTIVE", (11, ("x", "n", 2)), "db-2:8080")]
    m = merge.merge_membership(rows)
    assert m["incarnation"] == "new" and m["status"] == "ACTIVE" and m["address"] == "db-2:8080"
    assert m["incarnations"] == {"old": "REMOVED", "new": "ACTIVE"}


def test_a_late_entry_of_an_old_incarnation_does_not_revive_it():
    """Lo que cuenta es cuándo nació la incarnation (su entrada más antigua), no la última entrada que llegue."""
    rows = [row("old", "JOINING", (1, ("x", "o", 1))), row("new", "JOINING", (10, ("x", "n", 1))),
            row("old", "REMOVED", (99, ("x", "o", 9)))]
    assert merge.merge_membership(rows)["incarnation"] == "new"


def test_address_comes_from_the_latest_entry_that_has_one():
    rows = [row("i", "JOINING", (1, ("a", "i", 1)), "old:1"), row("i", "ACTIVE", (2, ("a", "i", 2))),
            row("i", "ACTIVE", (3, ("a", "i", 3)), "new:2")]
    assert merge.merge_membership(rows)["address"] == "new:2"
    assert merge.merge_membership([row("i", "ACTIVE", (1, ("a", "i", 1)))])["address"] is None


def test_membership_does_not_depend_on_the_order_of_the_rows():
    rows = [row("i1", "JOINING", (1, ("n", "i1", 1)), "a:1"), row("i1", "ACTIVE", (4, ("n", "i1", 2)), "b:2"),
            row("i2", "JOINING", (7, ("n", "i2", 1))), row("i2", "ACTIVE", (8, ("n", "i2", 2))),
            row("i1", "LEAVING", (9, ("n", "i1", 3)))]
    expected = merge.merge_membership(rows)
    for perm in itertools.permutations(rows):
        assert merge.merge_membership(list(perm)) == expected
    assert merge.merge_membership([]) == {}


# ------------------------------------------------------------------------------------------ versiones
def ver(aid, deleted=False):
    return {"version_id": aid, "attempt_id": aid, "deleted": deleted, "sha256": aid * 3}


def test_the_best_ranked_attempt_owns_the_canonical_version_and_the_rest_are_orphaned():
    out = merge.resolve_model_versions([ver("a"), ver("b"), ver("c")], ["b", "c", "a"])
    assert [(v["version_id"], v["canonical"], v["estado"]) for v in out] == [
        ("a", False, C.VERSION_ORPHANED), ("b", True, C.VERSION_ENTRENADO), ("c", False, C.VERSION_ORPHANED)]
    assert all(v["sha256"] for v in out)                  # nada se pierde: se conservan todos los campos


def test_deleting_the_canonical_version_promotes_the_next_best():
    out = merge.resolve_model_versions([ver("a"), ver("b", deleted=True)], ["b", "a"])
    assert {v["version_id"]: v["canonical"] for v in out} == {"a": True, "b": False}


def test_no_versions_alive_means_no_canonical():
    out = merge.resolve_model_versions([ver("a", deleted=True)], ["a"])
    assert out[0]["canonical"] is False
    assert merge.resolve_model_versions([], []) == []


def test_versions_of_unranked_attempts_come_after_ranked_ones_then_by_highest_id():
    out = merge.resolve_model_versions([ver("x"), ver("y"), ver("a")], ["a"])
    assert {v["version_id"] for v in out if v["canonical"]} == {"a"}
    out = merge.resolve_model_versions([ver("x"), ver("y")], [])
    assert {v["version_id"] for v in out if v["canonical"]} == {"y"}


def test_canonical_choice_does_not_depend_on_the_order_of_the_versions():
    versions = [ver(x) for x in "abcd"]
    ranking = ["c", "a", "d", "b"]
    for perm in itertools.permutations(versions):
        out = merge.resolve_model_versions(list(perm), ranking)
        assert [v["version_id"] for v in out if v["canonical"]] == ["c"]


def test_randomised_rank_is_a_strict_total_order():
    rnd = random.Random(7)
    for _ in range(200):
        attempts = [att(f"a{i}", revoked=rnd.random() < .3, batches=[rnd.randint(1, 5) for _ in range(rnd.randint(0, 4))])
                    for i in range(rnd.randint(1, 6))]
        ranking = merge.rank_attempts(attempts)
        assert sorted(ranking) == sorted(a["attempt_id"] for a in attempts)     # todos, sin repetir
        shuffled = attempts[:]
        rnd.shuffle(shuffled)
        assert merge.rank_attempts(shuffled) == ranking
