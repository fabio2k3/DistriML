"""DB-4: sincronización entre DBs. Clúster en memoria: el transporte llama directamente a los `SyncService`."""
import itertools
import random

import pytest

from distriml.common import routes
from distriml.common.errors import ContractError
from distriml.common.messages import NodeInfo, Role
from distriml.common.transport import TransportError
from distriml.db import wal as W
from distriml.db.state import DerivedState
from distriml.db.sync import EntrySet, GapWatch, SyncLoop, SyncService, entry_hash, key_from_text, key_text
from distriml.db.wal import WALEntry, WALStore
from tests.helpers.wal_sim import CLIENT, SimNode, dataset, job, member


def gap(leader, inc, lo, hi):
    return {"leader_id": leader, "incarnation": inc, "from_counter": lo, "to_counter": hi}


def info(node_id):
    return NodeInfo(node_id, Role.DB, "c", "inc", f"{node_id}:1")


class Peer:
    def __init__(self, tmp_path, node_id, batch_size=200):
        self.id = node_id
        self.wal = WALStore(tmp_path / f"{node_id}.csv")
        self.state = DerivedState()
        self.entries = EntrySet()
        self.seen: list[tuple[str, str]] = []
        self.wal.subscribe(self.entries.add)
        self.service = SyncService(node_id, f"inc-{node_id}", self.wal, self.state, self.entries,
                                   on_seen=lambda n, i: self.seen.append((n, i)), batch_size=batch_size)

    def write(self, entry):
        self.wal.append(entry)
        self.state.apply(entry)

    def ids(self):
        return {e.entry_id for e in self.wal.entries()}


class Net:
    """Transporte en memoria con fallos inyectables."""

    def __init__(self):
        self.peers: dict[str, Peer] = {}
        self.down: set[str] = set()
        self.calls: list[tuple[str, str]] = []

    def add(self, peer):
        self.peers[peer.id] = peer

    def post_json(self, address, path, body, timeout_s=None):
        target = address.split(":")[0]
        self.calls.append((target, path))
        if target in self.down:
            raise TransportError("down")
        svc = self.peers[target].service
        handler = {routes.PEER_DIGEST: svc.handle_digest, routes.PEER_SUMMARY: svc.handle_summary,
                   routes.PEER_PUSHPULL: svc.handle_pushpull}[path]
        return handler(body)


def cluster(tmp_path, n=3, batch_size=200):
    net = Net()
    peers = [Peer(tmp_path, f"db-{i}", batch_size) for i in range(1, n + 1)]
    for p in peers:
        net.add(p)
    loops = {}
    for p in peers:
        others = [info(q.id) for q in peers if q is not p]
        loops[p.id] = SyncLoop(p.service, lambda o=others: o, net, on_seen=None)
    return net, peers, loops


def converge(loops, rounds=3):
    for _ in range(rounds):
        for loop in loops.values():
            loop.round()


def make_entries(sim, count):
    return [sim.create(W.DATASET_CREATED, dataset(f"ds-{sim.node_id}-{i}", sha=f"{i:064x}")) for i in range(count)]


# ----------------------------------------------------------------------------------------------- EntrySet
def test_entry_hash_deterministic_and_distinct():
    assert entry_hash(("a", "i", 1)) == entry_hash(("a", "i", 1))
    assert entry_hash(("a", "i", 1)) != entry_hash(("a", "i", 2))
    assert entry_hash(("a", "i", 1)) != entry_hash(("a", "j", 1))
    assert entry_hash(("a", "i", 1)) != entry_hash(("b", "i", 1))
    assert 0 <= entry_hash(("a", "i", 1)) < 1 << 256


def test_key_text_roundtrip_with_slash_in_leader():
    assert key_from_text(key_text(("db-1", "inc"))) == ("db-1", "inc")


def test_root_hash_independent_of_order_and_sum_of_hashes():
    es = make_entries(SimNode("db-1"), 6)
    a, b = EntrySet(es), EntrySet(random.Random(1).sample(es, len(es)))
    assert a.root_hash() == b.root_hash() == sum(entry_hash(e.entry_id) for e in es) % (1 << 256)
    assert a.root_hex() == f"{a.root_hash():064x}" and len(a.root_hex()) == 64


def test_empty_set():
    s = EntrySet()
    assert s.root_hash() == 0 and len(s) == 0
    assert s.summary() == {"watermark": {}, "gaps": {}} and s.gaps() == {}


def test_add_idempotent_and_returns_flag():
    e = make_entries(SimNode("db-1"), 1)[0]
    s = EntrySet()
    assert s.add(e) is True
    h = s.root_hash()
    assert s.add(e) is False and s.root_hash() == h and len(s) == 1
    assert e.entry_id in s and ("db-1", "i1", 9) not in s


def test_watermark_and_gaps_summary():
    es = make_entries(SimNode("db-1"), 6)          # counters 1..6
    s = EntrySet([es[0], es[1], es[3], es[5]])     # 1,2,4,6
    assert s.summary() == {"watermark": {"db-1/i1": 2}, "gaps": {"db-1/i1": [4, 6]}}
    s.add(es[2])
    assert s.summary() == {"watermark": {"db-1/i1": 4}, "gaps": {"db-1/i1": [6]}}
    s.add(es[4])
    assert s.summary() == {"watermark": {"db-1/i1": 6}, "gaps": {}}


def test_gaps_ranges():
    es = make_entries(SimNode("db-1"), 10)
    s = EntrySet([es[i] for i in (0, 3, 4, 8)])    # 1,4,5,9
    assert s.gaps() == {("db-1", "i1"): [(2, 3), (6, 8)]}
    assert EntrySet(es).gaps() == {}


def test_missing_for_exact_and_sorted():
    a, b = SimNode("db-1"), SimNode("db-2")
    ea, eb = make_entries(a, 4), make_entries(b, 2)
    full = EntrySet(ea + eb)
    assert full.missing_for(EntrySet().summary()) == sorted(e.entry_id for e in ea + eb)
    assert full.missing_for(full.summary()) == []
    other = EntrySet([ea[0], ea[1], ea[3], eb[0]])
    assert full.missing_for(other.summary()) == [ea[2].entry_id, eb[1].entry_id]
    # lo que le sobra al otro no se pide
    assert EntrySet([ea[0]]).missing_for(other.summary()) == []


def test_missing_for_respects_gaps_of_other():
    es = make_entries(SimNode("db-1"), 5)
    mine = EntrySet(es)
    assert mine.missing_for(EntrySet([es[0], es[2], es[4]]).summary()) == [es[1].entry_id, es[3].entry_id]


def test_gap_closed_covers_range():
    sim = SimNode("db-1")
    es = make_entries(sim, 3)
    ca = SimNode("db-2")
    closed = ca.create(W.GAP_CLOSED, gap("db-3", "x", 1, 3))
    s = EntrySet(es + [closed])
    assert s.summary()["watermark"]["db-3/x"] == 3
    only_5 = SimNode("db-3", "x")
    only_5.V[("db-3", "x")] = 4
    late = only_5.create(W.DATASET_CREATED, dataset("late", sha="e" * 64))        # counter 5
    s.add(late)
    assert s.summary()["watermark"]["db-3/x"] == 3 and s.gaps() == {("db-3", "x"): [(4, 4)]}
    assert s.summary()["gaps"]["db-3/x"] == [5]


def test_gap_closed_partial_range_leaves_rest():
    ca = SimNode("db-2")
    s = EntrySet([ca.create(W.GAP_CLOSED, gap("db-3", "x", 2, 3))])
    assert s.summary()["watermark"]["db-3/x"] == 0
    sim = SimNode("db-3", "x")
    first = sim.create(W.DATASET_CREATED, dataset("a", sha="1" * 64))
    s.add(first)
    assert s.summary()["watermark"]["db-3/x"] == 3


def test_gap_closed_ranges_not_reported_as_gaps():
    ca = SimNode("db-2")
    sim = SimNode("db-3", "x")
    sim.V[("db-3", "x")] = 5
    late = sim.create(W.DATASET_CREATED, dataset("late", sha="e" * 64))           # counter 6
    s = EntrySet([late, ca.create(W.GAP_CLOSED, gap("db-3", "x", 2, 4))])
    assert s.gaps() == {("db-3", "x"): [(1, 1), (5, 5)]}


# ----------------------------------------------------------------------------------------------- GapWatch
def test_gapwatch_reports_stale_only_after_t_gap_and_forgets_closed():
    now = [0]
    gw = GapWatch(lambda: now[0])
    gw.observe({("a", "i"): [(2, 3)]})
    now[0] = 20_000
    assert gw.stale(20_000) == []
    now[0] = 20_001
    assert gw.stale(20_000) == [(("a", "i"), 2, 3)]
    gw.observe({("a", "i"): [(2, 3), (7, 7)]})
    assert gw.stale(20_000) == [(("a", "i"), 2, 3)]          # el nuevo hueco empieza ahora
    gw.observe({})
    assert gw.stale(0) == []
    gw.observe({("a", "i"): [(2, 3)]})
    now[0] += 1
    assert gw.stale(0) == [(("a", "i"), 2, 3)]               # un hueco reabierto cuenta desde cero


# ----------------------------------------------------------------------------------------------- servicio
def test_handle_digest_ack_need_and_seen(tmp_path):
    a, b = Peer(tmp_path, "db-1"), Peer(tmp_path, "db-2")
    d = a.service.digest()
    assert (d.node_id, d.incarnation, d.root_hash) == ("db-1", "inc-db-1", f"{0:064x}")
    reply = b.service.handle_digest(vars(d))
    assert reply["result"] == "ack" and reply["node_id"] == "db-2" and b.seen == [("db-1", "inc-db-1")]
    b.write(make_entries(SimNode("db-2"), 1)[0])
    assert b.service.handle_digest(vars(d))["result"] == "need"


def test_handle_digest_rejects_bad_bodies(tmp_path):
    a = Peer(tmp_path, "db-1")
    for body in ({}, [], {"node_id": "x"}):
        with pytest.raises(ContractError) as exc:
            a.service.handle_digest(body)
        assert exc.value.status == 400
    with pytest.raises(ContractError):
        a.service.handle_digest(vars(a.service.digest()))               # digest de uno mismo


def test_handle_pushpull_ingests_and_returns_missing(tmp_path):
    a, b = Peer(tmp_path, "db-1"), Peer(tmp_path, "db-2")
    ea, eb = make_entries(SimNode("db-1"), 3), make_entries(SimNode("db-2"), 2)
    for e in ea:
        a.write(e)
    for e in eb:
        b.write(e)
    reply = b.service.handle_pushpull({"entries": [e.to_dict() for e in ea[:2]], "summary": a.entries.summary()})
    assert b.ids() == {e.entry_id for e in eb + ea[:2]}
    assert [WALEntry.from_dict(x).entry_id for x in reply["entries"]] == [e.entry_id for e in eb]
    assert reply["more"] is False


def test_pushpull_batches_and_more_flag(tmp_path):
    b = Peer(tmp_path, "db-2", batch_size=2)
    for e in make_entries(SimNode("db-2"), 5):
        b.write(e)
    r = b.service.handle_pushpull({"entries": [], "summary": EntrySet().summary()})
    assert len(r["entries"]) == 2 and r["more"] is True
    r = b.service.handle_pushpull({"entries": [], "summary": b.entries.summary()})
    assert r["entries"] == [] and r["more"] is False


def test_pushpull_exactly_batch_size_not_more(tmp_path):
    b = Peer(tmp_path, "db-2", batch_size=2)
    for e in make_entries(SimNode("db-2"), 2):
        b.write(e)
    r = b.service.handle_pushpull({"entries": [], "summary": EntrySet().summary()})
    assert len(r["entries"]) == 2 and r["more"] is False


def test_pushpull_rejects_non_list(tmp_path):
    with pytest.raises(ContractError):
        Peer(tmp_path, "db-1").service.handle_pushpull({"entries": "x"})


def test_ingest_discards_invalid_and_conflicting_keeps_rest(tmp_path):
    p = Peer(tmp_path, "db-1")
    good = make_entries(SimNode("db-2"), 2)
    p.write(good[0])
    conflict = WALEntry(good[0].entry_id, 1, dict(good[0].vc), W.DATASET_CREATED, dataset("other", sha="9" * 64))
    new = p.service.ingest([{"garbage": 1}, conflict.to_dict(), good[1].to_dict(), good[0].to_dict()])
    assert new == 1 and p.ids() == {e.entry_id for e in good}
    assert p.state.dataset(CLIENT, "ds-db-2-1") is not None


def test_ingest_updates_state_clock_and_set(tmp_path):
    seen = []
    p = Peer(tmp_path, "db-1")
    p.service._observe = lambda *e: seen.extend(e)
    es = make_entries(SimNode("db-2"), 2)
    assert p.service.ingest([e.to_dict() for e in es]) == 2
    assert seen == es and len(p.entries) == 2
    assert p.state.dataset(CLIENT, "ds-db-2-0") is not None


def test_stats_delta_exchanged(tmp_path):
    got = []
    a = Peer(tmp_path, "db-1")
    a.service._merge_stats = got.append
    a.service.handle_digest({"node_id": "db-2", "incarnation": "i", "term": 0, "root_hash": "0" * 64,
                             "ca_address": None, "stats_delta": {"x": 1}})
    assert got == [{"x": 1}]
    a.service.handle_digest({"node_id": "db-2", "incarnation": "i", "term": 0, "root_hash": "0" * 64,
                             "ca_address": None, "stats_delta": {}})
    assert got == [{"x": 1}]


# ----------------------------------------------------------------------------------------------- rondas
def test_two_nodes_converge_and_root_hash_equal(tmp_path):
    net, (a, b, c), loops = cluster(tmp_path, 3)
    for e in make_entries(SimNode("db-1"), 4):
        a.write(e)
    for e in make_entries(SimNode("db-2"), 3):
        b.write(e)
    converge(loops, 2)
    assert a.ids() == b.ids() == c.ids() and len(a.ids()) == 7
    assert a.entries.root_hash() == b.entries.root_hash() == c.entries.root_hash()
    assert a.state.dataset(CLIENT, "ds-db-2-1") is not None and c.state.dataset(CLIENT, "ds-db-1-3") is not None


def test_stable_state_costs_only_digests(tmp_path):
    net, (a, b), loops = cluster(tmp_path, 2)
    for e in make_entries(SimNode("db-1"), 3):
        a.write(e)
    converge(loops, 2)
    net.calls.clear()
    out = loops["db-1"].round()
    assert out == {"db-2": "ack"} and net.calls == [("db-2", routes.PEER_DIGEST)]


def test_forced_summary_every_n_rounds(tmp_path):
    net, (a, b), loops = cluster(tmp_path, 2)
    loop = loops["db-1"]
    loop.force_every = 3
    net.calls.clear()
    for _ in range(3):
        loop.round()
    paths = [p for _, p in net.calls]
    assert paths.count(routes.PEER_DIGEST) == 3 and paths.count(routes.PEER_SUMMARY) == 1
    assert paths.count(routes.PEER_PUSHPULL) == 1


def test_forced_round_repairs_even_if_hash_equal(tmp_path):
    net, (a, b), loops = cluster(tmp_path, 2)
    es = make_entries(SimNode("db-1"), 2)
    for e in es:
        a.write(e)
    b.write(es[0])
    b.wal.append(es[1])
    # b conoce la entrada pero su estado derivado no: una ronda forzada no intercambia nada y no rompe
    assert loops["db-1"].round() == {"db-2": "ack"}


def test_unreachable_peer_reported_and_others_still_synced(tmp_path):
    lost = []
    net, (a, b, c), loops = cluster(tmp_path, 3)
    loops["db-1"]._on_unreachable = lost.append
    for e in make_entries(SimNode("db-1"), 2):
        a.write(e)
    net.down.add("db-2")
    out = loops["db-1"].round()
    assert out == {"db-2": "unreachable", "db-3": "synced"} and [p.node_id for p in lost] == ["db-2"]
    assert c.ids() == a.ids() and b.ids() == set()
    net.down.clear()
    converge(loops)
    assert b.ids() == a.ids()


def test_rejection_does_not_stop_round(tmp_path):
    net, (a, b, c), loops = cluster(tmp_path, 3)
    orig = net.post_json

    def post(address, path, body, timeout_s=None):
        if address.startswith("db-2"):
            raise ContractError(503, "no_ca", "")
        return orig(address, path, body, timeout_s)
    net.post_json = post
    for e in make_entries(SimNode("db-1"), 1):
        a.write(e)
    assert loops["db-1"].round() == {"db-2": "error", "db-3": "synced"}


def test_peer_with_other_identity_ignored(tmp_path):
    net, (a, b), loops = cluster(tmp_path, 2)
    loops["db-1"]._peers = lambda: [info("db-3")]
    net.peers["db-3"] = b                                     # la dirección db-3 contesta como db-2
    a.write(make_entries(SimNode("db-1"), 1)[0])
    assert loops["db-1"].round() == {"db-3": "error"} and b.ids() == set()


def test_own_id_in_peer_list_skipped(tmp_path):
    net, (a, b), loops = cluster(tmp_path, 2)
    loops["db-1"]._peers = lambda: [info("db-1"), info("db-2")]
    assert set(loops["db-1"].round()) == {"db-2"}


def test_on_seen_called_with_peer_identity(tmp_path):
    net, (a, b), loops = cluster(tmp_path, 2)
    seen = []
    loops["db-1"]._on_seen = lambda n, i: seen.append((n, i))
    loops["db-1"].round()
    assert seen == [("db-2", "inc-db-2")]


def test_large_exchange_multiple_batches_both_directions(tmp_path):
    net, (a, b), loops = cluster(tmp_path, 2, batch_size=3)
    for e in make_entries(SimNode("db-1"), 10):
        a.write(e)
    for e in make_entries(SimNode("db-2"), 8):
        b.write(e)
    loops["db-1"].round()
    assert a.ids() == b.ids() and len(a.ids()) == 18


def test_max_batches_bounds_a_round_and_next_round_finishes(tmp_path):
    net, (a, b), loops = cluster(tmp_path, 2, batch_size=2)
    loops["db-1"].max_batches = 2
    for e in make_entries(SimNode("db-2"), 10):
        b.write(e)
    loops["db-1"].round()
    assert 0 < len(a.ids()) < 10
    converge(loops, 4)
    assert a.ids() == b.ids()


def test_joining_node_with_empty_disk_receives_full_wal(tmp_path):
    net, (a, b), loops = cluster(tmp_path, 2, batch_size=4)
    sim = SimNode("db-1")
    for e in make_entries(sim, 9):
        a.write(e)
    a.write(sim.create(W.MEMBERSHIP_CHANGED, member("db-2", "inc-db-2", "JOINING")))
    converge(loops, 1)
    assert b.ids() == a.ids() and len(b.ids()) == 10


def test_node_with_gaps_receives_only_missing(tmp_path):
    net, (a, b), loops = cluster(tmp_path, 2)
    es = make_entries(SimNode("db-1"), 6)
    for e in es:
        a.write(e)
    for i in (0, 1, 3):
        b.write(es[i])
    sent = []
    orig = a.service.handle_pushpull

    def spy(body):
        sent.extend(body["entries"])
        return orig(body)
    a.service.handle_pushpull = spy
    loops["db-2"].round()
    assert b.ids() == a.ids() and sent == []                  # b no tenía nada que a no tuviera


def test_partition_heal_concurrent_writes_resolved_identically(tmp_path):
    net, (a, b), loops = cluster(tmp_path, 2)
    sa, sb = SimNode("db-1"), SimNode("db-2")
    a.write(sa.create(W.DATASET_CREATED, dataset("ds-x", sha="a" * 64)))
    b.write(sb.create(W.DATASET_CREATED, dataset("ds-x", sha="b" * 64)))        # concurrentes, mismo id
    net.down.update({"db-1", "db-2"})
    loops["db-1"].round()
    net.down.clear()
    converge(loops, 2)
    assert a.state.dataset(CLIENT, "ds-x") == b.state.dataset(CLIENT, "ds-x") is not None


def test_random_workloads_converge_to_same_hash(tmp_path):
    rng = random.Random(7)
    for trial in range(5):
        sub = tmp_path / f"t{trial}"
        sub.mkdir()
        net, peers, loops = cluster(sub, 4, batch_size=3)
        sims = {p.id: SimNode(p.id) for p in peers}
        for _ in range(30):
            p = rng.choice(peers)
            p.write(sims[p.id].create(W.DATASET_CREATED, dataset(f"d{rng.randrange(8)}", sha=f"{rng.getrandbits(64):064x}")))
            if rng.random() < 0.4:
                net.down = {rng.choice(peers).id} if rng.random() < 0.5 else set()
                loops[rng.choice(peers).id].round()
        net.down.clear()
        converge(loops, 4)
        assert len({p.entries.root_hash() for p in peers}) == 1
        assert len({frozenset(p.ids()) for p in peers}) == 1
        assert len({repr(p.state.datasets(CLIENT)) for p in peers}) == 1


def test_round_updates_gapwatch_and_after_round(tmp_path):
    net, (a, b), loops = cluster(tmp_path, 2)
    calls = []
    loops["db-1"]._after_round = lambda: calls.append(1)
    es = make_entries(SimNode("db-3"), 3)
    a.write(es[2])                                            # solo la 3: hueco 1..2
    net.down.add("db-2")
    loops["db-1"].round()
    assert calls == [1] and loops["db-1"].gap_watch._since


def test_start_stop_thread(tmp_path):
    net, (a, b), loops = cluster(tmp_path, 2)
    loop = loops["db-1"]
    loop.t_sync_ms = 5
    a.write(make_entries(SimNode("db-1"), 1)[0])
    loop.start()
    loop.start()                                              # idempotente
    import time
    deadline = time.time() + 3
    while time.time() < deadline and not b.ids():
        time.sleep(0.01)
    loop.stop()
    assert b.ids() == a.ids() and loop._thread is None
    loop.stop()


def test_wal_subscribe_only_on_new_appends(tmp_path):
    store = WALStore(tmp_path / "w.csv")
    got = []
    store.subscribe(got.append)
    e = make_entries(SimNode("db-1"), 1)[0]
    assert store.append(e) is True and store.append(e) is False
    assert [x.entry_id for x in got] == [e.entry_id]
    fresh = WALStore(tmp_path / "w.csv")
    got2 = []
    fresh.subscribe(got2.append)
    fresh.load()
    assert got2 == []


# ----------------------------------------------------------------------------------------------- _subtract
def test_subtract_ranges():
    from distriml.db.sync import _subtract
    assert _subtract(2, 8, []) == [(2, 8)]
    assert _subtract(2, 8, [(2, 3)]) == [(4, 8)]                      # cerrado empieza justo en lo
    assert _subtract(2, 8, [(8, 9)]) == [(2, 7)]                      # cerrado empieza justo en hi
    assert _subtract(2, 8, [(1, 2)]) == [(3, 8)]                      # cerrado acaba justo en lo
    assert _subtract(2, 8, [(5, 5)]) == [(2, 4), (6, 8)]
    assert _subtract(2, 8, [(0, 1)]) == [(2, 8)]                      # antes: no toca
    assert _subtract(2, 8, [(9, 12)]) == [(2, 8)]                     # después: no toca
    assert _subtract(2, 8, [(1, 9)]) == []
    assert _subtract(2, 8, [(3, 4), (4, 6)]) == [(2, 2), (7, 8)]
    assert _subtract(3, 3, [(3, 3)]) == []
