"""El esqueleto debe importar completo y los parámetros por defecto deben coincidir con el diseño."""
import importlib
import pkgutil

import distriml
from distriml.common.config import Config, load_config


def test_all_modules_import():
    for m in pkgutil.walk_packages(distriml.__path__, "distriml."):
        if m.name.endswith("__main__"):
            continue
        importlib.import_module(m.name)


def test_default_timings():
    c = Config()
    assert (c.t_sync_ms, c.t_fail_ms, c.t_confirm_ms, c.t_lease_ms) == (2000, 6000, 4000, 10000)
    assert (c.t_stable_ms, c.t_gap_ms, c.t_disc_ms, c.epsilon_ms) == (10000, 20000, 10000, 1000)
    assert c.t_fail_ms == 3 * c.t_sync_ms and c.t_confirm_ms == 2 * c.t_sync_ms and c.t_lease_ms == 5 * c.t_sync_ms


def test_load_config_env(monkeypatch):
    monkeypatch.setenv("DISTRIML_SEEDS", "a:1, b:2")
    monkeypatch.setenv("DISTRIML_NODE_ID", "db-1")
    c = load_config()
    assert c.seeds == ("a:1", "b:2") and c.node_id == "db-1"
