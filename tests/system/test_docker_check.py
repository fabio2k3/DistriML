"""El script `tests/docker/docker_check.py` se prueba contra un `docker` simulado que ejecuta procesos reales.

Comprueba que el script (no Docker) hace bien su trabajo: que los 50 controles pasan con un sistema sano y que se
ponen en rojo cuando falla el sistema (un kill que no mata, un reinicio de la DB que pierde el disco).
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.system
ROOT = Path(__file__).resolve().parents[2]


def run_check(tmp_path, broken=None):
    env = {**os.environ, "DOCKER": f"{sys.executable} {ROOT / 'tests/docker/fake_docker.py'}",
           "FAKE_DOCKER_STATE": str(tmp_path / "state")}
    if broken:
        env["FAKE_BREAK"] = broken
    p = subprocess.run([sys.executable, str(ROOT / "tests/docker/docker_check.py"), "--log-dir", str(tmp_path / "logs")],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    summary = next((tmp_path / "logs").iterdir()) / "summary.txt"
    return p.returncode, summary.read_text(), next((tmp_path / "logs").iterdir())


def test_healthy_system_passes_every_check(tmp_path):
    rc, summary, logdir = run_check(tmp_path)
    assert rc == 0, summary
    assert "FAIL" not in summary and "50/50" in summary
    assert (logdir / "run.log").stat().st_size > 0
    assert sorted(p.name for p in (logdir / "nodes").iterdir()) == ["chk-db1.log", "chk-w1.log", "chk-w2.log"]


def test_a_kill_that_does_not_kill_is_reported(tmp_path):
    rc, summary, _ = run_check(tmp_path, "kill_noop")
    assert rc == 1 and "FAIL  la DB detectó la pérdida" in summary


def test_a_db_that_loses_its_disk_on_restart_is_reported(tmp_path):
    rc, summary, _ = run_check(tmp_path, "start_wipes")
    assert rc == 1 and "FAIL  datasets, jobs y modelos idénticos" in summary


def test_a_client_that_hangs_is_cut_recorded_and_removed(tmp_path, monkeypatch):
    """Un comando que no termina se corta, queda en el log y su contenedor se elimina: no tumba el script."""
    import argparse
    import importlib.util
    spec = importlib.util.spec_from_file_location("docker_check", ROOT / "tests/docker/docker_check.py")
    dc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dc)
    fake = tmp_path / "docker.sh"
    fake.write_text(f'echo "$@" >> {tmp_path}/calls\nif [ "$1" = run ]; then echo salida; echo aviso >&2; exec sleep 30; fi\n')
    monkeypatch.setenv("DOCKER", f"sh {fake}")
    h = dc.Harness(argparse.Namespace(prefix="chk", timeout_scale=1.0, log_dir=str(tmp_path / "logs"), big_rows=10,
                                      big_epochs=1))
    rc, body, err = h.cli("jobs", timeout=1)
    assert rc == dc.TIMED_OUT and body is None and "aviso" in err and "[TIMEOUT]" in err
    assert (tmp_path / "calls").read_text().splitlines()[-1] == "rm -f chk-cli"
    assert "salida" in (h.logdir / "run.log").read_text()
