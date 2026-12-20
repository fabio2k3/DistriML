import pytest

from distriml.db import vclock
from distriml.db.quorum import quorum


@pytest.mark.parametrize("n,q", [(1, 1), (2, 2), (3, 2), (4, 3), (5, 3), (7, 4)])
def test_quorum(n, q):
    assert quorum(n) == q


def test_quorum_rejects_empty():
    with pytest.raises(ValueError):
        quorum(0)


A = ("a", "i1")
B = ("b", "i1")


def test_causal_order():
    e1 = {A: 1}
    e2 = {A: 2, B: 1}
    assert vclock.happened_before(e1, e2)
    assert not vclock.happened_before(e2, e1)
    assert not vclock.concurrent(e1, e2)


def test_concurrent_and_merge():
    x = {A: 2}
    y = {B: 3}
    assert vclock.concurrent(x, y)
    assert vclock.merge(x, y) == {A: 2, B: 3}
    assert vclock.merge(x, y) == vclock.merge(y, x)           # conmutativa
    assert vclock.merge(x, x) == x                            # idempotente


def test_weight_respects_causality():
    e1 = {A: 1}
    e2 = {A: 2, B: 1}
    assert vclock.weight(e1) < vclock.weight(e2)
    assert vclock.tie_key(e1, ("a", "i1", 1)) < vclock.tie_key(e2, ("a", "i1", 2))


def test_tie_break_is_total_and_identical_everywhere():
    x, y = {A: 2}, {B: 2}                                     # concurrentes, mismo peso
    kx = vclock.tie_key(x, ("a", "i1", 2))
    ky = vclock.tie_key(y, ("b", "i1", 2))
    assert kx != ky and (kx < ky) != (ky < kx)
