#!/usr/bin/env python3
"""`docker` de pega para probar `docker_check.py` sin demonio de Docker.

Implementa solo los subcomandos que usa el script, y los ejecuta como procesos locales reales (`python -m
distriml.db.main`, etc.): un contenedor = un proceso, un volumen = un directorio, `kill` = SIGKILL, `stop` = SIGTERM.
El estado vive en $FAKE_DOCKER_STATE. Sirve para validar la lógica del script, no a Docker ni a las imágenes.
"""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE = Path(os.environ.get("FAKE_DOCKER_STATE", "/tmp/fake-docker"))
DB_ALIAS = "distriml-db"
FAST = {"DISTRIML_LEASE_MS": "4000", "DISTRIML_RENEW_MS": "1000", "DISTRIML_POLL_MS": "300", "DISTRIML_T_DISC_MS": "800"}


def load():
    f = STATE / "state.json"
    return json.loads(f.read_text()) if f.exists() else {"ports": {}, "containers": {}, "networks": [], "volumes": []}


def save(st):
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / "state.json").write_text(json.dumps(st))


def port_for(st, name):
    if name not in st["ports"]:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            st["ports"][name] = s.getsockname()[1]
    return st["ports"][name]


def alive(c):
    try:
        os.kill(c["pid"], 0)
        return not Path(f"/proc/{c['pid']}/stat").read_text().split()[2] == "Z"
    except (OSError, FileNotFoundError, IndexError):
        return False


def reap(c):
    """Espera al proceso si ya terminó y guarda su código de salida."""
    try:
        pid, status = os.waitpid(c["pid"], os.WNOHANG)
    except ChildProcessError:
        return
    if pid:
        c["exit"] = os.waitstatus_to_exitcode(status)


def start_container(st, name):
    c = st["containers"][name]
    port = port_for(st, name)
    vol = STATE / "vol" / c["volume"]
    vol.mkdir(parents=True, exist_ok=True)
    seeds = [f"127.0.0.1:{st['ports'][n]}" for n, cc in st["containers"].items() if cc["alias"] == DB_ALIAS]
    seeds += [f"127.0.0.1:{st['ports'][n]}" for n in st.get("db_names", []) if f"127.0.0.1:{st['ports'][n]}" not in seeds]
    env = {**os.environ, **FAST, **c["env"], "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1",
           "DISTRIML_ADVERTISE": f"127.0.0.1:{port}", "DISTRIML_API_HOST": "127.0.0.1", "DISTRIML_API_PORT": str(port),
           "DISTRIML_DATA_DIR": str(vol), "DISTRIML_SEEDS": ",".join(seeds)}
    env.pop("DISTRIML_DNS_NAME", None)
    log = open(STATE / f"{name}.log", "ab")
    proc = subprocess.Popen([sys.executable, "-m", f"distriml.{c['kind']}.main"], cwd=ROOT, env=env,
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    c.update(pid=proc.pid, exit=None)
    # esperar a que escuche para que `docker run -d` devuelva ya con el nodo en pie
    deadline = time.time() + 15
    while time.time() < deadline and proc.poll() is None:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.3).close()
            break
        except OSError:
            time.sleep(0.1)


def parse_run(argv):
    o = {"env": {}, "vols": [], "alias": None, "name": None, "net": None, "detach": False, "rm": False}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "-d":
            o["detach"] = True
        elif a == "--rm":
            o["rm"] = True
        elif a in ("--name", "--network", "--network-alias", "-e", "-v"):
            v = argv[i + 1]
            i += 1
            if a == "--name":
                o["name"] = v
            elif a == "--network":
                o["net"] = v
            elif a == "--network-alias":
                o["alias"] = v
            elif a == "-e":
                k, _, val = v.partition("=")
                o["env"][k] = val
            else:
                o["vols"].append(v)
        else:
            o["image"], o["args"] = a, argv[i + 1:]
            return o
        i += 1
    raise SystemExit("docker run: falta la imagen")


def cmd_run(st, argv):
    o = parse_run(argv)
    if o["image"] == "distriml-client":
        db = next((n for n, c in st["containers"].items() if c["alias"] == DB_ALIAS), None) or (st.get("db_names") or [None])[-1]
        home = samples = None
        for v in o["vols"]:
            src, dst = v.split(":")[0], v.split(":")[1]
            if dst.startswith("/home/user"):
                home = STATE / "vol" / src
            elif dst == "/samples":
                samples = src
        args = [(samples + "/" + a[len("/samples/"):]) if a.startswith("/samples/") else a for a in o["args"]]
        home.mkdir(parents=True, exist_ok=True)
        if db is None or not alive(st["containers"].get(db, {"pid": -1})):
            print("error de conexión: la DB no responde", file=sys.stderr)
        env = {**os.environ, "PYTHONPATH": str(ROOT), "DISTRIML_HOME": str(home),
               "DISTRIML_URL": f"http://127.0.0.1:{st['ports'][db]}" if db else "http://127.0.0.1:1"}
        return subprocess.run([sys.executable, "-m", "distriml.client", *args], cwd=ROOT, env=env).returncode
    name = o["name"]
    if name in st["containers"]:
        print(f"conflicto: el contenedor {name} ya existe", file=sys.stderr)
        return 125
    kind = "db" if o["image"] == "distriml-db" else "worker"
    volume = next(v.split(":")[0] for v in o["vols"] if v.endswith(":/data"))
    st["containers"][name] = {"kind": kind, "env": o["env"], "alias": o["alias"], "volume": volume, "pid": -1, "exit": None}
    if o["alias"] == DB_ALIAS:
        st.setdefault("db_names", [])
        if name not in st["db_names"]:
            st["db_names"].append(name)
    port_for(st, name)
    start_container(st, name)
    print("f" * 64)
    return 0


def stop_proc(c, sig, wait=20):
    if alive(c):
        os.kill(c["pid"], sig)
        deadline = time.time() + wait
        while time.time() < deadline and alive(c):
            reap(c)
            time.sleep(0.1)
        reap(c)
        if alive(c):
            os.kill(c["pid"], signal.SIGKILL)
            reap(c)
            c["exit"] = 137
    else:
        reap(c)


def main(argv):
    st = load()
    cmd = argv[0]
    rc = 0
    if cmd == "version":
        print("29.1.3")
    elif cmd == "image":
        print("sha256:fake")
    elif cmd == "network":
        if argv[1] == "create":
            st["networks"].append(argv[2])
    elif cmd == "volume":
        for v in argv[3:] if argv[2] == "-f" else argv[2:]:
            shutil.rmtree(STATE / "vol" / v, ignore_errors=True)
    elif cmd == "run":
        rc = cmd_run(st, argv[1:])
    elif cmd == "rm":
        for n in [a for a in argv[1:] if not a.startswith("-")]:
            c = st["containers"].pop(n, None)
            if c:
                stop_proc(c, signal.SIGKILL, 5)
    elif cmd == "kill" and os.environ.get("FAKE_BREAK") == "kill_noop":
        print(argv[1])                              # avería simulada: kill que no mata
    elif cmd == "kill":
        c = st["containers"][argv[1]]
        stop_proc(c, signal.SIGKILL, 5)
        c["exit"] = 137
        print(argv[1])
    elif cmd == "stop":
        name = argv[-1]
        c = st["containers"][name]
        stop_proc(c, signal.SIGTERM, 20)
        print(name)
    elif cmd == "start":
        if os.environ.get("FAKE_BREAK") == "start_wipes" and st["containers"][argv[1]]["kind"] == "db":
            shutil.rmtree(STATE / "vol" / st["containers"][argv[1]]["volume"], ignore_errors=True)   # avería simulada
        start_container(st, argv[1])
        print(argv[1])
    elif cmd == "logs":
        f = STATE / f"{argv[1]}.log"
        if argv[1] not in st["containers"] and not f.exists():
            print(f"Error: No such container: {argv[1]}", file=sys.stderr)
            rc = 1
        else:
            sys.stdout.write(f.read_text(errors="replace") if f.exists() else "")
    elif cmd == "inspect":
        c = st["containers"].get(argv[-1])
        if c is None:
            rc = 1
        else:
            reap(c)
            print(c["exit"] if c["exit"] is not None else 0 if not alive(c) else "")
    elif cmd == "ps":
        for n, c in st["containers"].items():
            reap(c)
            if alive(c) or "-a" in argv:
                print(n)
    else:
        print(f"fake docker: subcomando no soportado: {cmd}", file=sys.stderr)
        rc = 2
    save(st)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
