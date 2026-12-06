"""Self-hosted HTTP verification API.

Endpoints: GET /health, POST /verify, POST /search (PNG body).
Binds to loopback by default; require a token before exposing it to a
network. No third-party dependency.

SPDX-License-Identifier: CC-BY-NC-SA-4.0
Copyright (c) 2026 Loïc Bachetta
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import __version__
from .verify import certificate, decode_png, search_bytes, verify_bytes

MAX_BODY_DEFAULT = 8 * 1024 * 1024
RATE_LIMIT_DEFAULT = 120  # requests per minute per IP


class VerifyAPIHandler(BaseHTTPRequestHandler):
    server_version = "code8-api/" + __version__
    protocol_version = "HTTP/1.1"

    token = None            # required when set ("Authorization: Bearer <token>")
    rate_limit = RATE_LIMIT_DEFAULT
    max_body = MAX_BODY_DEFAULT
    _hits = {}              # ip -> [timestamps]
    _lock = threading.Lock()

    # ----- plumbing -----

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers",
                         "Authorization, Content-Type")

    def _json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self):
        if self.token is None:
            return True
        header = self.headers.get("Authorization", "")
        return header == "Bearer " + self.token

    def _rate_ok(self):
        ip = self.client_address[0]
        now = time.monotonic()
        with self._lock:
            hits = [t for t in self._hits.get(ip, []) if now - t < 60.0]
            if len(hits) >= self.rate_limit:
                self._hits[ip] = hits
                return False
            hits.append(now)
            self._hits[ip] = hits
            return True

    def _read_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > self.max_body:
            self._json(413, {"error": "image trop volumineuse "
                                      f"(max {self.max_body} octets)"})
            return None
        return self.rfile.read(length)

    @staticmethod
    def _int_param(qs, name, default, minimum=None):
        if name not in qs:
            return default
        try:
            value = int(qs[name][0])
        except ValueError:
            raise ValueError(f"paramètre '{name}' invalide")
        if minimum is not None and value < minimum:
            raise ValueError(f"paramètre '{name}' doit être >= {minimum}")
        return value

    # ----- routes -----

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        if not self._rate_ok():
            self._json(429, {"error": "limite de débit atteinte "
                                      f"({self.rate_limit}/min)"})
            return
        if urlparse(self.path).path == "/health":
            self._json(200, {"status": "ok", "engine": "code8",
                             "version": __version__})
        else:
            self._json(404, {"error": "route inconnue (GET /health)"})

    def do_POST(self):
        if not self._rate_ok():
            self._json(429, {"error": "limite de débit atteinte "
                                      f"({self.rate_limit}/min)"})
            return
        if not self._authorized():
            self._json(401, {"error": "token requis : "
                                      "Authorization: Bearer <token>"})
            return
        path = urlparse(self.path).path
        qs = parse_qs(urlparse(self.path).query)
        body = self._read_body()
        if body is None:
            return
        try:
            if path == "/verify":
                seed = self._int_param(qs, "seed", None, minimum=0)
                if seed is None:
                    self._json(400, {"error": "paramètre 'seed' requis"})
                    return
                depth = self._int_param(qs, "depth", 8, minimum=1)
                tileable = qs.get("tileable", ["0"])[0] in ("1", "true", "yes")
                result = verify_bytes(body, seed, depth=depth,
                                      tileable=tileable)
                if "reason" not in result:
                    result["verified"] = result["ok"]
                    result["engine"] = "code8 " + __version__
                    result["certificate"] = certificate(result)
                self._json(200, result)
            elif path == "/search":
                depth = self._int_param(qs, "depth", 8, minimum=1)
                max_seed = self._int_param(qs, "max_seed", 999, minimum=0)
                tileable = qs.get("tileable", ["0"])[0] in ("1", "true", "yes")
                matches = search_bytes(body, depth=depth, tileable=tileable,
                                       max_seed=max_seed)
                for m in matches:
                    m["verified"] = m["ok"]
                    m["engine"] = "code8 " + __version__
                self._json(200, {"matches": matches, "max_seed": max_seed,
                                 "depth": depth})
            else:
                self._json(404, {"error": "route inconnue "
                                          "(POST /verify, POST /search)"})
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
        except Exception:
            self._json(400, {"error": "PNG illisible ou invalide"})

    def log_message(self, fmt, *args):
        pass  # keep self-hosted logs quiet; override for verbose


def create_server(host="127.0.0.1", port=8077, token=None,
                  rate_limit=RATE_LIMIT_DEFAULT, max_body=MAX_BODY_DEFAULT):
    """Builds the verification API server (not started)."""
    handler = type("BoundVerifyAPIHandler", (VerifyAPIHandler,), {
        "token": token,
        "rate_limit": rate_limit,
        "max_body": max_body,
        "_hits": {},
        "_lock": threading.Lock(),
    })
    return ThreadingHTTPServer((host, port), handler)


def serve(host="127.0.0.1", port=8077, token=None,
          rate_limit=RATE_LIMIT_DEFAULT, max_body=MAX_BODY_DEFAULT):
    httpd = create_server(host, port, token, rate_limit, max_body)
    print(f"code8 verification API v{__version__} — http://{host}:{port}")
    print("  POST /verify?seed=<n>&depth=<d>&tileable=0|1   (body: PNG)")
    print("  POST /search?depth=<d>&max_seed=<n>&tileable=0|1 (body: PNG)")
    print("  GET  /health")
    if token is None:
        print("ATTENTION : aucun token défini (--token ou CODE8_API_TOKEN) — "
              "ne pas exposer au-delà de la machine locale.")
    elif host not in ("127.0.0.1", "localhost"):
        print("ATTENTION : écoute non-loopback avec token — assurez-vous de "
              "servir en HTTPS derrière un proxy.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
