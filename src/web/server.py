"""Web frontend for the RAG bot.
A small HTTP server. Serves the single-page UI in src/web/static/index.html.
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STATIC = Path(__file__).resolve().parent / "static"

## Handles every HTTP request the server receives.
class Handler(BaseHTTPRequestHandler):

    def _send(self, code, body, ctype="application/json"):
        """Send a response with the given status code.

        Bytes are sent as-is; any other body is encoded as JSON.
        """
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        """Serve the HTML page at "/"; any other path is a 404."""
        if self.path in ("/", "/index.html"):
            self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        else:
            self._send(404, {"error": "not found"})

    ## Print one line per request, prefixed with [web].
    def log_message(self, fmt, *args):
        print(f"[web] {self.address_string()} {fmt % args}")


## Parse command-line options (--host, --port) and run the server until Ctrl+C.
def main():
    p = argparse.ArgumentParser(description="RAG bot web frontend")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Serving on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
