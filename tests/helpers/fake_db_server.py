"""Base de datos FALSA por HTTP, para probar el worker como proceso sin la DB real.
        
Envuelve `FakeDB`, sube el dataset iris, crea un job y muestra su estado hasta que termine.
"""
from __future__ import annotations

import dataclasses
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import Body, FastAPI, Request, Response
from fastapi.responses import JSONResponse

from distriml.common import catalog, routes
from distriml.common.errors import ContractError
from distriml.common.ids import sha256_hex
from distriml.common.messages import HelloReply, NodeInfo, Role
from tests.helpers.fake_db import FakeDB

ADDRESS = ("127.0.0.1", 9000)
CLIENT = "demo"


def build_app(db: FakeDB) -> FastAPI:
    app = FastAPI()
    me = NodeInfo("db-falsa", Role.DB, db.cfg.cluster_id, "demo", f"{ADDRESS[0]}:{ADDRESS[1]}")

    @app.exception_handler(ContractError)
    def contract_error(request: Request, exc: ContractError):
        return JSONResponse(exc.to_body(), status_code=exc.status)

    @app.post(routes.NODE_HELLO)
    def hello():
        return HelloReply(me).to_dict()

    @app.post(routes.WORKER_REGISTER)
    def register(body: dict = Body(...)):
        return dataclasses.asdict(db.register_worker(body["worker_id"]))

    @app.post(routes.WORKER_REQUEST_JOB)
    def request_job(body: dict = Body(...)):
        assignment = db.request_job(body["worker_id"])
        return None if assignment is None else dataclasses.asdict(assignment)

    @app.post(routes.WORKER_RENEW)
    def renew(body: dict = Body(...)):
        return {"result": db.renew_lease(**body)}

    @app.post(routes.WORKER_CHECKPOINT)
    def checkpoint(body: dict = Body(...)):
        return {"result": db.upload_checkpoint(**body)}

    @app.post(routes.WORKER_COMPLETE)
    def complete(body: dict = Body(...)):
        return {"result": db.complete_job(**body)}

    @app.post(routes.WORKER_FAILURE)
    def failure(body: dict = Body(...)):
        db.report_failure(**body)
        return {}

    @app.post(routes.WORKER_UNAVAILABLE)
    def unavailable_artifact(body: dict = Body(...)):
        db.report_unavailable(**body)
        return {}

    @app.put(routes.ARTIFACT)
    async def put_artifact(sha256: str, request: Request):
        db.put_artifact(sha256, await request.body())
        return {"stored": True}

    @app.get(routes.ARTIFACT)
    def get_artifact(sha256: str):
        return Response(db.get_artifact(sha256), media_type="application/octet-stream")

    return app


def main() -> None:
    db = FakeDB()
    data = (Path(__file__).resolve().parents[2] / "data" / "samples" / "iris.csv").read_bytes()
    dataset = db.create_dataset(CLIENT, "ds-1", "iris.csv", sha256_hex(data), len(data), data)
    model = next(m for m in catalog.list_definitions() if m["algorithm"] == "sgd_logistic")
    job = db.create_job(CLIENT, "job-1", dataset["dataset_id"], model["model_def_id"])

    config = uvicorn.Config(build_app(db), host=ADDRESS[0], port=ADDRESS[1], log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    print(f"DB falsa en {ADDRESS[0]}:{ADDRESS[1]}; arranca ahora el worker. Ctrl+C para salir.", flush=True)
    try:
        last = None
        while thread.is_alive():
            state = db.get_job(CLIENT, job["job_id"])
            now = (state["estado"], state["last_confirmed_batch"], state["total_batches"])
            if now != last:
                print("job: {}  batch {}/{}".format(*now), flush=True)
                last = now
            time.sleep(0.5)
    except KeyboardInterrupt:
        server.should_exit = True


if __name__ == "__main__":
    main()