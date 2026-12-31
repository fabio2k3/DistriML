"""Clúster de procesos reales en localhost para las pruebas de sistema.

Cada nodo es un proceso `python -m distriml.<tipo>.main` con su propio directorio de datos, igual que un contenedor:
los fallos son SIGKILL (cae sin avisar) o SIGTERM (parada ordenada) y "volver con el disco intacto" es relanzar el
nodo con el mismo `data_dir`.
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
FAST = {"DISTRIML_LEASE_MS": "2500", "DISTRIML_RENEW_MS": "700", "DISTRIML_POLL_MS": "250",
        "DISTRIML_T_DISC_MS": "700", "DISTRIML_LOG_LEVEL": "INFO"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Proc:
    def __init__(self, kind: str, node_id: str, port: int, data_dir: Path, seeds: list[str], log_dir: Path, extra=None):
        self.kind, self.node_id, self.port, self.data_dir = kind, node_id, port, data_dir
        self.seeds, self.log_path = seeds, log_dir / f"{node_id}.log"
        self.extra = extra or {}
        self.popen: subprocess.Popen | None = None

    @property
    def address(self) -> str:
        return f"127.0.0.1:{self.port}"

    def start(self) -> None:
        assert self.popen is None or self.popen.poll() is not None, f"{self.node_id} ya está corriendo"
        env = {**os.environ, **FAST, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1",
               "DISTRIML_NODE_ID": self.node_id, "DISTRIML_API_HOST": "127.0.0.1",
               "DISTRIML_API_PORT": str(self.port), "DISTRIML_ADVERTISE": self.address,
               "DISTRIML_DATA_DIR": str(self.data_dir), "DISTRIML_SEEDS": ",".join(self.seeds), **self.extra}
        log = open(self.log_path, "ab")
        self.popen = subprocess.Popen([sys.executable, "-m", f"distriml.{self.kind}.main"], cwd=ROOT, env=env,
                                      stdout=log, stderr=subprocess.STDOUT)

    def alive(self) -> bool:
        return self.popen is not None and self.popen.poll() is None

    def kill(self) -> None:
        """SIGKILL: el nodo cae sin avisar."""
        if self.alive():
            self.popen.kill()
            self.popen.wait(timeout=10)

    def terminate(self) -> int:
        """SIGTERM: parada ordenada; devuelve el código de salida."""
        self.popen.send_signal(signal.SIGTERM)
        return self.popen.wait(timeout=20)

    def log(self) -> str:
        return self.log_path.read_text(errors="replace") if self.log_path.exists() else ""


class Cluster:
    def __init__(self, tmp: Path, n_workers: int = 2):
        self.tmp = tmp
        (tmp / "logs").mkdir(exist_ok=True)
        self.db = Proc("db", "db1", free_port(), tmp / "db1", [], tmp / "logs")
        seeds = [self.db.address]
        self.db.seeds = seeds
        self.workers = [Proc("worker", f"w{i}", free_port(), tmp / f"w{i}", seeds, tmp / "logs")
                        for i in range(1, n_workers + 1)]

    @property
    def url(self) -> str:
        return f"http://{self.db.address}"

    def start(self, workers: bool = True) -> None:
        self.db.start()
        self.wait_db()
        if workers:
            for w in self.workers:
                w.start()

    def wait_db(self, timeout: float = 30.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            assert self.db.alive(), f"la DB murió al arrancar:\n{self.db.log()[-2000:]}"
            try:
                if httpx.get(f"{self.url}/health", timeout=1.0).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        raise TimeoutError(f"la DB no respondió:\n{self.db.log()[-2000:]}")

    def stop(self) -> None:
        for p in [*self.workers, self.db]:
            if p.alive():
                p.popen.send_signal(signal.SIGTERM)
        for p in [*self.workers, self.db]:
            if p.popen is not None:
                try:
                    p.popen.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.popen.kill()
                    p.popen.wait()

    def logs(self) -> str:
        return "\n".join(f"===== {p.node_id}\n{p.log()[-3000:]}" for p in [self.db, *self.workers])
