"""Ruta HTTP de descubrimiento (POST /node/hello) La usan los dos tipos de nodo: worker y DB"""
from __future__ import annotations

from fastapi import APIRouter, Body, FastAPI
from fastapi.responses import JSONResponse

from distriml.common.errors import ContractError, bad_request
from distriml.common.messages import Hello
from distriml.common.routes import NODE_HELLO
from distriml.discovery.discovery import Discovery


def hello_router(discovery: Discovery) -> APIRouter:
    """Router que se puede montar en cualquier aplicación FastAPI"""
    router = APIRouter()

    @router.post(NODE_HELLO)
    def hello(body: dict = Body(...)):
        try:
            try:
                greeting = Hello.from_dict(body)
            except (KeyError, ValueError, TypeError):
                raise bad_request("invalid_hello", "saludo mal formado") from None
            return discovery.handle_hello(greeting).to_dict()
        except ContractError as exc:
            return JSONResponse(exc.to_body(), status_code=exc.status)

    return router


def node_app(discovery: Discovery) -> FastAPI:
    """Aplicación mínima de un nodo que solo necesita responder saludos (el worker)"""
    app = FastAPI()
    app.include_router(hello_router(discovery))
    return app