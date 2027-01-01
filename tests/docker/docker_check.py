#!/usr/bin/env python3
"""Comprobación del Hito 1 sobre contenedores Docker reales.

Ejecuta por consola los mismos comandos `docker` que harías a mano (red, DB, workers, cliente, fallos) y deja TODO
registrado en un directorio de logs para revisarlo después:

    docker-check-logs/<fecha>/run.log      cada comando, su salida (stdout/stderr) y su código de salida
    docker-check-logs/<fecha>/summary.txt  una línea PASS/FAIL por comprobación
    docker-check-logs/<fecha>/nodes/*.log  `docker logs` de cada contenedor al terminar

Uso (desde la raíz del repo, con las tres imágenes ya construidas o cargadas):

    python3 tests/docker/docker_check.py

Solo usa la librería estándar. Usa nombres propios (prefijo `chk-`) para no tocar los contenedores que ya tengas.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TIMED_OUT = 124
IMAGES = ("distriml-db", "distriml-worker", "distriml-client")


class Check:
    def __init__(self, name: str, ok: bool, detail: str = ""):
        self.name, self.ok, self.detail = name, ok, detail


class Harness:
    def __init__(self, args):
        self.docker = shlex.split(os.environ.get("DOCKER", "docker"))
        self.prefix = args.prefix
        self.net = f"{self.prefix}-net"
        self.db = f"{self.prefix}-db1"
        self.workers = [f"{self.prefix}-w1", f"{self.prefix}-w2"]
        self.client_vol = f"{self.prefix}-client"
        self.scale = args.timeout_scale
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.logdir = Path(args.log_dir) / stamp
        (self.logdir / "nodes").mkdir(parents=True, exist_ok=True)
        self.runlog = open(self.logdir / "run.log", "a", encoding="utf-8")
        self.samples = Path(tempfile.mkdtemp(prefix="distriml-samples-"))
        shutil.copy(ROOT / "data" / "samples" / "iris.csv", self.samples / "iris.csv")
        (self.samples / "big.csv").write_bytes(_big_csv(args.big_rows))
        self.checks: list[Check] = []
        self.last_job: dict | None = None
        self.hp_big = ["--hp", "batch_size=5", "--hp", f"epochs={args.big_epochs}"]

    # ------------------------------------------------------------------------------------------------ registro
    def log(self, text: str = "") -> None:
        line = f"{datetime.now():%H:%M:%S} {text}"
        self.runlog.write(line + "\n")
        self.runlog.flush()
        print(line, flush=True)

    def sh(self, *cmd: str, timeout: float = 120, quiet: bool = False) -> tuple[int, str, str]:
        full = [*self.docker, *cmd]
        if not quiet:
            self.log("$ " + " ".join(shlex.quote(c) for c in full))
        t0 = time.time()
        try:
            p = subprocess.run(full, capture_output=True, text=True, timeout=timeout * self.scale)
            rc, out, err = p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired as exc:
            # aquí stdout/stderr llegan como bytes aunque se pida text=True
            rc, out, err = TIMED_OUT, _text(exc.stdout), _text(exc.stderr) + "\n[TIMEOUT]"
        except FileNotFoundError:
            rc, out, err = 127, "", f"no se encontró el comando {full[0]!r}"
        if not quiet:
            for label, text in (("out", out), ("err", err)):
                for ln in text.rstrip().splitlines():
                    self.log(f"    {label}| {ln}")
            self.log(f"    [rc={rc} {time.time() - t0:.1f}s]")
        return rc, out, err

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.checks.append(Check(name, bool(ok), detail))
        self.log(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  -> {detail}" if detail else ""))
        return bool(ok)

    def section(self, title: str) -> None:
        self.log("")
        self.log("=" * 8 + f" {title} " + "=" * 8)

    # ------------------------------------------------------------------------------------------------ nodos
    def run_db(self) -> tuple[int, str, str]:
        return self.sh("run", "-d", "--name", self.db, "--network", self.net, "--network-alias", "distriml-db",
                       "-e", "DISTRIML_NODE_ID=" + self.db, "-e", f"DISTRIML_ADVERTISE={self.db}:8080",
                       "-e", "DISTRIML_DNS_NAME=distriml-db", "-v", f"{self.db}-data:/data", "distriml-db")

    def run_worker(self, name: str) -> tuple[int, str, str]:
        return self.sh("run", "-d", "--name", name, "--network", self.net,
                       "-e", "DISTRIML_NODE_ID=" + name, "-e", f"DISTRIML_ADVERTISE={name}:8080",
                       "-e", "DISTRIML_DNS_NAME=distriml-db", "-v", f"{name}-data:/data", "distriml-worker")

    def node_log(self, name: str) -> str:
        _, out, err = self.sh("logs", name, quiet=True)
        return out + err

    def wait_for(self, fn, timeout: float, every: float = 1.0):
        deadline = time.time() + timeout * self.scale
        last = None
        while time.time() < deadline:
            last = fn()
            if last:
                return last
            time.sleep(every)
        return last

    def registered(self, name: str) -> bool:
        return "registrado en la DB" in self.node_log(name)

    # ------------------------------------------------------------------------------------------------ cliente
    def cli(self, *args: str, timeout: float = 150, quiet: bool = False):
        """Ejecuta una orden de la consola del cliente en un contenedor efímero. Devuelve (rc, json|None, stderr)."""
        name = f"{self.prefix}-cli"
        rc, out, err = self.sh("run", "--rm", "--name", name, "--network", self.net, "-e", "DISTRIML_URL=http://distriml-db:8080",
                               "-v", f"{self.client_vol}:/home/user/.distriml",
                               "-v", f"{self.samples}:/samples:ro", "distriml-client", *args,
                               timeout=timeout, quiet=quiet)
        if rc == TIMED_OUT:                        # el contenedor sigue vivo aunque se corte `docker run`
            self.sh("rm", "-f", name, quiet=True)
        try:
            return rc, json.loads(out), err
        except (json.JSONDecodeError, ValueError):
            return rc, None, err if err else out

    def wait_job(self, job_id: str, timeout: float = 180) -> dict | None:
        def poll():
            rc, job, _ = self.cli("job", job_id, quiet=True)
            return job if rc == 0 and job and job["estado"] in ("COMPLETADO", "FALLIDO", "CANCELADO") else None
        job = self.wait_for(poll, timeout, 1.0)
        # se deja constancia de la última consulta en el log y se guarda por si hubo timeout
        self.last_job = self.cli("job", job_id)[1]
        return job

    def job_text(self, job: dict | None) -> str:
        j = job or self.last_job
        return f"{j['estado']} {j['last_confirmed_batch']}/{j['total_batches']}" if j else "sin datos"

    def submit(self, dataset_id: str, model: str, *hp: str) -> str | None:
        rc, job, _ = self.cli("submit", "--dataset", dataset_id, "--model", model, *hp)
        return job["job_id"] if rc == 0 and job else None

    # ------------------------------------------------------------------------------------------------ limpieza
    def cleanup(self) -> None:
        names = [self.db, *self.workers]
        self.sh("rm", "-f", *names, f"{self.prefix}-cli", quiet=True)
        self.sh("volume", "rm", "-f", *(f"{n}-data" for n in names), self.client_vol, quiet=True)
        self.sh("network", "rm", self.net, quiet=True)

    def collect_logs(self) -> None:
        self.section("logs de los contenedores")
        self.sh("ps", "-a")
        for name in [self.db, *self.workers]:
            rc, out, err = self.sh("logs", name, quiet=True)
            (self.logdir / "nodes" / f"{name}.log").write_text(out + err, encoding="utf-8")
            self.log(f"guardado nodes/{name}.log ({len((out + err).splitlines())} líneas, rc={rc})")

    def summary(self) -> int:
        failed = [c for c in self.checks if not c.ok]
        lines = [f"{'PASS' if c.ok else 'FAIL'}  {c.name}" + (f"  -> {c.detail}" if c.detail and not c.ok else "")
                 for c in self.checks]
        lines += ["", f"{len(self.checks) - len(failed)}/{len(self.checks)} comprobaciones correctas"]
        text = "\n".join(lines)
        (self.logdir / "summary.txt").write_text(text + "\n", encoding="utf-8")
        self.section("resumen")
        for ln in lines:
            self.log(ln)
        self.log(f"logs en: {self.logdir}")
        return 1 if failed else 0


def _text(data: bytes | str | None) -> str:
    return data.decode("utf-8", "replace") if isinstance(data, bytes) else data or ""


def _big_csv(rows: int) -> bytes:
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["a", "b", "c", "label"])
    for i in range(rows):
        w.writerow([i % 7, (i * 3) % 11, (i * 5) % 13, i % 2])
    return out.getvalue().encode()


# ---------------------------------------------------------------------------------------------------- escenarios
def scenario_prerequisites(h: Harness) -> bool:
    h.section("0. requisitos")
    rc, out, _ = h.sh("version", "--format", "{{.Server.Version}}")
    if not h.check("el demonio de Docker responde", rc == 0, out.strip()):
        return False
    ok = True
    for image in IMAGES:
        ok &= h.check(f"imagen {image} disponible", h.sh("image", "inspect", image, "--format", "{{.Id}}")[0] == 0)
    return ok


def scenario_boot(h: Harness) -> bool:
    h.section("1. red, DB y workers")
    h.cleanup()
    h.check("crear la red", h.sh("network", "create", h.net)[0] == 0)
    h.check("arrancar la DB", h.run_db()[0] == 0)
    for w in h.workers:
        h.check(f"arrancar {w}", h.run_worker(w)[0] == 0)
    for w in h.workers:
        ok = h.wait_for(lambda w=w: h.registered(w), 45)
        h.check(f"{w} se registró en la DB", ok)
    up = h.sh("ps", "--filter", f"name={h.prefix}-", "--format", "{{.Names}}")[1].split()
    return h.check("los 3 contenedores siguen vivos", len(up) == 3, " ".join(sorted(up)))


def scenario_job(h: Harness) -> str | None:
    h.section("2. un job completo desde el cliente")
    rc, _, err = h.cli("init", "dockercheck")
    h.check("init crea la identidad", rc == 0, err.strip() if rc else "")
    rc, models, _ = h.cli("models")
    algos = {m["algorithm"] for m in models} if rc == 0 and models else set()
    h.check("el catálogo incluye sgd_logistic", "sgd_logistic" in algos, f"{len(algos)} algoritmos")
    rc, ds, _ = h.cli("upload", "/samples/iris.csv", "--request-id", "chk-up-1")
    if not h.check("upload del dataset", rc == 0 and ds and ds.get("n_rows") == 150, str(ds)):
        return None
    rc, ds2, _ = h.cli("upload", "/samples/iris.csv", "--request-id", "chk-up-1")
    h.check("reintentar con el mismo request-id es idempotente", ds2 and ds2["dataset_id"] == ds["dataset_id"])
    rc, dss, _ = h.cli("datasets")
    h.check("datasets lista exactamente uno", rc == 0 and dss is not None and len(dss) == 1)
    job_id = h.submit(ds["dataset_id"], "sgd_logistic", "--hp", "batch_size=10", "--hp", "epochs=5")
    if not h.check("submit devuelve un job_id", bool(job_id)):
        return None
    job = h.wait_job(job_id, 120)
    h.check("el job termina COMPLETADO con todos los batches",
            job is not None and job["estado"] == "COMPLETADO"
            and job["last_confirmed_batch"] == job["total_batches"] == 75,
            h.job_text(job))
    rc, mine, _ = h.cli("models", "--mine")
    h.check("aparece un modelo entrenado", rc == 0 and mine is not None and len(mine) == 1)
    if rc == 0 and mine:
        mid = mine[0]["model_id"]
        rc, pred, err = h.cli("predict", mid, "--features", "5.1,3.5,1.4,0.2")
        h.check("predict responde", rc == 0 and pred is not None, (err or str(pred))[:200])
        rc, _, err = h.cli("versions", mid)
        h.check("versions responde", rc == 0, err.strip()[:200])
        rc, _, err = h.cli("stats", mid)
        h.check("stats responde", rc == 0, err.strip()[:200])
    rc, metrics, _ = h.cli("metrics", job_id)
    h.check("metrics trae la métrica final", rc == 0 and metrics and metrics.get("final", {}).get("accuracy") is not None)
    return ds["dataset_id"]


def scenario_kill_worker(h: Harness) -> None:
    h.section("3. matar un worker a mitad de job")
    rc, big, _ = h.cli("upload", "/samples/big.csv")
    if not h.check("subir el dataset grande", rc == 0 and big is not None):
        return
    job_id = h.submit(big["dataset_id"], "sgd_logistic", *h.hp_big)
    if not h.check("enviar el job largo", bool(job_id)):
        return

    def assigned():
        return next((w for w in h.workers if f"job {job_id[:8]} asignado" in h.node_log(w)), None)
    victim = h.wait_for(assigned, 40, 0.5)
    if not h.check("un worker recibe el job", bool(victim), str(victim)):
        return
    time.sleep(2 * h.scale)
    rc, mid, _ = h.cli("job", job_id)
    h.check("el job sigue en marcha cuando se mata al worker",
            rc == 0 and mid is not None and mid["estado"] != "COMPLETADO" and mid["last_confirmed_batch"] > 0,
            f"{mid and mid['estado']} {mid and mid['last_confirmed_batch']}/{mid and mid['total_batches']}")
    h.check(f"docker kill {victim}", h.sh("kill", victim)[0] == 0)
    job = h.wait_job(job_id, 300)
    h.check("el job termina COMPLETADO pese a la caída",
            job is not None and job["estado"] == "COMPLETADO" and job["last_confirmed_batch"] == job["total_batches"],
            h.job_text(job))
    seen = job or h.last_job or {}
    h.check("la DB detectó la pérdida (lost_count >= 1)", seen.get("lost_count", 0) >= 1, str(seen.get("lost_count")))
    survivor = next(w for w in h.workers if w != victim)
    h.check("el worker superviviente terminó el job", f"job {job_id[:8]} COMPLETADO" in h.node_log(survivor))
    h.check("vuelve el worker caído (docker start)", h.sh("start", victim)[0] == 0)
    h.check(f"{victim} se registra otra vez", h.wait_for(lambda: h.node_log(victim).count("registrado en la DB") >= 2, 45))


def snapshot(h: Harness) -> dict:
    return {k: h.cli(*cmd, quiet=True)[1] for k, cmd in
            {"datasets": ("datasets",), "jobs": ("jobs",), "models": ("models", "--mine")}.items()}


def scenario_db_restart(h: Harness, dataset_id: str | None) -> None:
    h.section("4. la DB cae y vuelve con su disco")
    idle = h.wait_for(lambda: h.cli("jobs", "--estado", "EN_EJECUCION", quiet=True)[1] == [], 120)
    h.check("no queda ningún job en ejecución antes de parar la DB", bool(idle))
    before = snapshot(h)
    h.check("hay estado previo que comparar", all(v for v in before.values()))
    h.check("docker stop de la DB", h.sh("stop", "-t", "15", h.db)[0] == 0)
    rc, _, _ = h.cli("jobs")
    h.check("con la DB parada el cliente termina con un error (ni datos ni bloqueo)", rc not in (0, TIMED_OUT), f"rc={rc}")
    h.check("docker start de la DB", h.sh("start", h.db)[0] == 0)
    up = h.wait_for(lambda: h.cli("datasets", quiet=True)[0] == 0, 45)
    h.check("la DB vuelve a responder", bool(up))
    after = snapshot(h)
    h.check("datasets, jobs y modelos idénticos tras el reinicio (WAL)", before == after,
            "" if before == after else "difieren")
    if dataset_id:
        job_id = h.submit(dataset_id, "gaussian_nb")
        job = h.wait_job(job_id, 120) if job_id else None
        h.check("la DB reiniciada sigue repartiendo trabajo", job is not None and job["estado"] == "COMPLETADO")


def scenario_db_wipe(h: Harness) -> None:
    h.section("5. la DB vuelve con el disco vacío")
    h.check("docker rm -f de la DB", h.sh("rm", "-f", h.db)[0] == 0)
    h.check("borrar el volumen de la DB", h.sh("volume", "rm", f"{h.db}-data")[0] == 0)
    h.check("arrancar una DB nueva", h.run_db()[0] == 0)
    up = h.wait_for(lambda: h.cli("datasets", quiet=True)[0] == 0, 45)
    h.check("la DB nueva responde", bool(up))
    rc, dss, _ = h.cli("datasets")
    h.check("empieza sin datasets", rc == 0 and dss == [])
    rc, ds, _ = h.cli("upload", "/samples/iris.csv")
    job_id = h.submit(ds["dataset_id"], "gaussian_nb") if rc == 0 and ds else None
    job = h.wait_job(job_id, 150) if job_id else None
    h.check("los workers trabajan con la DB nueva", job is not None and job["estado"] == "COMPLETADO",
            str(job and job["estado"]))


def scenario_graceful_stop(h: Harness) -> None:
    h.section("6. parada ordenada de todos los nodos")
    for name in [*h.workers, h.db]:
        h.sh("stop", "-t", "20", name)
        rc, out, _ = h.sh("inspect", "-f", "{{.State.ExitCode}}", name)
        h.check(f"{name} sale con código 0", rc == 0 and out.strip() == "0", out.strip())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log-dir", default=str(ROOT / "docker-check-logs"))
    ap.add_argument("--prefix", default="chk")
    ap.add_argument("--keep", action="store_true", help="no borrar contenedores, volúmenes ni red al terminar")
    ap.add_argument("--timeout-scale", type=float, default=1.0, help="multiplica todos los tiempos de espera")
    ap.add_argument("--big-rows", type=int, default=1500)
    ap.add_argument("--big-epochs", type=int, default=8)
    args = ap.parse_args()
    h = Harness(args)
    h.log(f"logs en {h.logdir}")
    try:
        if scenario_prerequisites(h) and scenario_boot(h):
            dataset_id = scenario_job(h)
            scenario_kill_worker(h)
            scenario_db_restart(h, dataset_id)
            scenario_db_wipe(h)
            scenario_graceful_stop(h)
    except Exception as exc:                       # un fallo inesperado del propio script también queda registrado
        import traceback
        h.check("el script no falló por un error propio", False, repr(exc))
        h.log(traceback.format_exc())
    finally:
        h.collect_logs()
        if not args.keep:
            h.section("limpieza")
            h.cleanup()
        code = h.summary()
        shutil.rmtree(h.samples, ignore_errors=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
