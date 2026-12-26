import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from distriml.common.errors import ContractError
from distriml.common.transport import PeerClient, TransportError


class Handler(BaseHTTPRequestHandler):
    def _reply(self, status, body=b""):
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _body(self):
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def do_POST(self):
        body = self._body()
        if self.path == "/echo":
            self._reply(200, body)
        elif self.path == "/nothing":
            self._reply(200, b"null")
        elif self.path == "/busy":
            error = {"status": 503, "reason": "no_ca", "message": "sin coordinador", "retry_after": 2.0}
            self._reply(503, json.dumps({"error": error}).encode())
        else:
            self._reply(500, b"boom")

    def do_PUT(self):
        self._reply(200, json.dumps({"stored": self._body() == b"\x00\x01"}).encode())

    def do_GET(self):
        self._reply(200, b"\x00\x01")

    def do_HEAD(self):
        self._reply(200 if self.path == "/yes" else 404)

    def log_message(self, *args):
        pass


@pytest.fixture
def address():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_json_and_bytes(address):
    client = PeerClient()
    assert client.post_json(address, "/echo", {"a": 1}) == {"a": 1}
    assert client.post_json(address, "/nothing", {}) is None
    assert client.put_bytes(address, "/x", b"\x00\x01") == {"stored": True}
    assert client.get_bytes(address, "/x") == b"\x00\x01"
    assert client.head(address, "/yes") is True
    assert client.head(address, "/no") is False


def test_contract_error_is_rebuilt(address):
    with pytest.raises(ContractError) as info:
        PeerClient().post_json(address, "/busy", {})
    assert (info.value.status, info.value.reason, info.value.retry_after) == (503, "no_ca", 2.0)


def test_unexpected_status_is_transport_error(address):
    with pytest.raises(TransportError):
        PeerClient().post_json(address, "/other", {})


def test_nobody_listening_is_transport_error():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(TransportError):
        PeerClient(timeout_s=1).get_bytes(f"127.0.0.1:{port}", "/x")


def test_silent_node_times_out():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        with pytest.raises(TransportError):
            PeerClient().get_bytes(f"127.0.0.1:{s.getsockname()[1]}", "/x", timeout_s=0.2)