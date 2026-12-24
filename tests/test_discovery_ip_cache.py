import os

import pytest

from distriml.discovery.ip_cache import IpCache


def test_most_recent_address_goes_first_and_list_is_limited(tmp_path):
    cache = IpCache(tmp_path / "ip-cache.json", max_per_node=2)
    for address in ("a:1", "b:1", "a:1", "c:1"):
        cache.record("db1", address)
    assert cache.get("db1") == ["c:1", "a:1"]
    assert cache.get("otro") == []


def test_saved_cache_is_loaded_again(tmp_path):
    path = tmp_path / "nuevo" / "ip-cache.json"
    cache = IpCache(path)
    cache.record("db1", "a:1")
    cache.record("db2", "a:1")
    cache.save()
    assert IpCache(path).get("db1") == ["a:1"]
    assert IpCache(path).all_addresses() == ["a:1"]


@pytest.mark.parametrize("content", [b"{roto", b"[1, 2]", b"\xff\xfe"])
def test_damaged_file_starts_empty(tmp_path, content):
    path = tmp_path / "ip-cache.json"
    path.write_bytes(content)
    assert IpCache(path).all_addresses() == []


def test_failed_save_keeps_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "ip-cache.json"
    cache = IpCache(path)
    cache.record("db1", "a:1")
    cache.save()

    def fail(*args):
        raise OSError("disco lleno")

    monkeypatch.setattr(os, "replace", fail)
    cache.record("db1", "b:1")
    with pytest.raises(OSError):
        cache.save()
    assert IpCache(path).get("db1") == ["a:1"]
    assert [p.name for p in tmp_path.iterdir()] == ["ip-cache.json"]