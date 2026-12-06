import http.client
import json
import threading

import numpy as np
import pytest

from code8 import __version__
from code8.api import create_server
from code8.art import png_bytes, render


@pytest.fixture()
def server():
    httpd = create_server(host="127.0.0.1", port=0, token="secret-token")
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address
    yield host, port
    httpd.shutdown()


@pytest.fixture()
def client(server):
    host, port = server

    class Client:
        def request(self, method, path, body=None, token="secret-token"):
            conn = http.client.HTTPConnection(host, port, timeout=30)
            headers = {}
            if token is not None:
                headers["Authorization"] = "Bearer " + token
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
            conn.close()
            return resp.status, json.loads(data)

    return Client()


def png_of(seed, size=32, depth=6):
    return png_bytes(render(size=size, depth=depth, seed=seed))


def test_health(client):
    status, payload = client.request("GET", "/health", token=None)
    assert status == 200
    assert payload == {"status": "ok", "engine": "code8",
                       "version": __version__}


def test_verify_ok(client):
    status, payload = client.request(
        "POST", "/verify?seed=42&depth=6", body=png_of(42))
    assert status == 200
    assert payload["verified"] is True and payload["ok"] is True
    assert payload["match_pct"] == 100.0
    assert payload["seed"] == 42 and payload["size"] == 32
    assert "SHA-256" in payload["certificate"]


def test_verify_wrong_seed(client):
    status, payload = client.request(
        "POST", "/verify?seed=43&depth=6", body=png_of(42))
    assert status == 200
    assert payload["verified"] is False
    assert payload["match_pct"] < 1.0


def test_verify_missing_seed(client):
    status, payload = client.request("POST", "/verify", body=png_of(42))
    assert status == 400
    assert "seed" in payload["error"]


def test_verify_bad_png(client):
    status, payload = client.request("POST", "/verify?seed=1", body=b"not a png")
    assert status == 400


def test_search_finds_seed(client):
    status, payload = client.request(
        "POST", "/search?depth=6&max_seed=100", body=png_of(37))
    assert status == 200
    assert [m["seed"] for m in payload["matches"]] == [37]
    assert payload["matches"][0]["verified"] is True


def test_search_non_square_rejected(client):
    pixels = render(size=32, depth=6, seed=1)[:16]
    status, payload = client.request("POST", "/search", body=png_bytes(pixels))
    assert status == 400


def test_auth_required(server):
    host, port = server

    class NoAuth:
        def __init__(self):
            self.token = None

    # server fixture always has a token; a request without it must fail
    conn = http.client.HTTPConnection(host, port, timeout=30)
    conn.request("POST", "/verify?seed=1", body=png_of(1))
    resp = conn.getresponse()
    payload = json.loads(resp.read())
    conn.close()
    assert resp.status == 401
    assert "token" in payload["error"]


def test_wrong_token_rejected(client):
    status, payload = client.request("POST", "/verify?seed=1",
                                     body=png_of(1), token="wrong")
    assert status == 401


def test_open_server_without_token():
    httpd = create_server(host="127.0.0.1", port=0, token=None)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address
    try:
        conn = http.client.HTTPConnection(host, port, timeout=30)
        conn.request("POST", "/verify?seed=42&depth=6", body=png_of(42))
        resp = conn.getresponse()
        payload = json.loads(resp.read())
        conn.close()
        assert resp.status == 200
        assert payload["verified"] is True
    finally:
        httpd.shutdown()


def test_oversized_body_rejected():
    httpd = create_server(host="127.0.0.1", port=0, token=None, max_body=10)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address
    try:
        conn = http.client.HTTPConnection(host, port, timeout=30)
        conn.request("POST", "/verify?seed=1", body=b"x" * 100)
        resp = conn.getresponse()
        payload = json.loads(resp.read())
        conn.close()
        assert resp.status == 413
    finally:
        httpd.shutdown()


def test_rate_limit():
    httpd = create_server(host="127.0.0.1", port=0, token=None, rate_limit=3)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address
    try:
        statuses = []
        for _ in range(5):
            conn = http.client.HTTPConnection(host, port, timeout=30)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            statuses.append(resp.status)
            resp.read()
            conn.close()
        assert statuses[:3] == [200, 200, 200]
        assert statuses[3:] == [429, 429]
    finally:
        httpd.shutdown()


def test_unknown_route(client):
    status, payload = client.request("POST", "/nope", body=png_of(1))
    assert status == 404
