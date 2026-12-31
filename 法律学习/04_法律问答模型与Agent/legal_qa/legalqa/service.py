"""Local JSON API; private questions are neither indexed nor logged."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json

from .tools import Tools


def serve(agent, host="127.0.0.1", port=8765):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def send_json(self, status, value):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, {"status": "ok", "snapshot_id": agent.corpus.snapshot_id,
                                     "indexed_articles": len(agent.corpus.articles),
                                     "model_configured": agent.model is not None,
                                     "legal_review": "pending"})
            else:
                self.send_json(404, {"error": "unknown_route"})

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 65536:
                    self.send_json(413, {"error": "request_body_must_be_1_to_65536_bytes"})
                    return
                request = json.loads(self.rfile.read(length))
                if self.path == "/ask":
                    response = agent.ask(request)
                elif self.path == "/calculate-amount":
                    if not isinstance(request, dict) or set(request) != {"formula_id", "inputs", "snapshot_id"}:
                        raise ValueError("amount_request_schema_mismatch")
                    response = Tools(agent.corpus, agent.retriever).call("calculate_amount", **request)
                else:
                    self.send_json(404, {"error": "unknown_route"})
                    return
                self.send_json(200, response)
            except (ValueError, TypeError) as error:
                self.send_json(400, {"error": str(error)})
            except Exception:
                self.send_json(500, {"error": "internal_error"})

    server = ThreadingHTTPServer((host, port), Handler)
    # Read timeout bounds incomplete local requests; header/body size is bounded above.
    original_get_request = server.get_request

    def get_request():
        socket, address = original_get_request()
        socket.settimeout(30)
        return socket, address

    server.get_request = get_request
    print(f"Legal QA API: http://{host}:{port} ({agent.corpus.snapshot_id})", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
