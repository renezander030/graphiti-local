"""A model that is still loading is waited for; an address nobody answers on is not."""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kg_mcp import doctor
from kg_mcp.config import Settings


def _settings(port: int) -> Settings:
    return Settings.model_validate(
        {
            "embedder": {
                "model": "nomic-embed-text",
                "dimensions": 768,
                "api_url": f"http://127.0.0.1:{port}/v1",
            }
        }
    )


@pytest.fixture
def slow_server():
    """Accepts at once and answers after ``delay`` seconds."""
    stop = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        delay = 0.0

        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if stop.wait(self.delay):
                return
            body = json.dumps({"data": [{"embedding": [0.0] * 768}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], Handler
    stop.set()
    server.shutdown()
    server.server_close()


def test_the_limits_fit_a_cold_model():
    assert doctor.TIMEOUT == 8
    assert doctor.EMBEDDER_TIMEOUT == 120


def test_an_answer_after_the_connection_limit_passes(slow_server, monkeypatch):
    port, handler = slow_server
    handler.delay = 0.6
    monkeypatch.setattr(doctor, "TIMEOUT", 0.2)
    result = doctor.check_embedder(_settings(port))
    assert result["status"] == "ok", result
    assert "768 dimensions" in result["detail"]


def test_no_answer_says_the_model_may_still_be_loading(slow_server, monkeypatch):
    port, handler = slow_server
    handler.delay = 30
    monkeypatch.setattr(doctor, "EMBEDDER_TIMEOUT", 0.3, raising=False)
    result = doctor.check_embedder(_settings(port))
    assert result["status"] == "fail"
    assert "may still be loading" in result["detail"]
    assert "run kg doctor again" in result["detail"]


def test_a_refused_connection_fails_at_once():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    started = time.monotonic()
    result = doctor.check_embedder(_settings(port))
    assert time.monotonic() - started < 5
    assert result["status"] == "fail"
    assert "unreachable" in result["detail"]
    assert "loading" not in result["detail"]


def test_a_dead_address_gets_the_short_limit(monkeypatch):
    limits = []

    def never(address, timeout, *args):
        limits.append(timeout)
        raise TimeoutError("timed out")

    monkeypatch.setattr(socket, "create_connection", never)
    result = doctor.check_embedder(_settings(9))
    assert limits == [doctor.TIMEOUT]
    assert "unreachable" in result["detail"]
