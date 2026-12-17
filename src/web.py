"""HTTP server for the loan eligibility web app (local and Render)."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os

import joblib

from main import DATA, OUTPUT, ROOT, Application, predict, train

MAX_BODY_BYTES = 8192
HTML = "text/html; charset=utf-8"
PAGES = {
    "/": ("index.html", HTML),
    "/app": ("app.html", HTML),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/logo.svg": ("logo.svg", "image/svg+xml"),
    "/favicon.ico": ("logo.svg", "image/svg+xml"),
}
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src https://fonts.gstatic.com; img-src 'self' data:; "
        "connect-src 'self'; frame-ancestors 'none'; base-uri 'self'"
    ),
}


def public_result(result):
    """Return only the fields the web app needs."""
    models = result["models"]
    return {
        "decision": result["predicted_eligibility"],
        "approval_score": result["utility"]["approved"],
        "models": {
            "naive_bayes": models["naive_bayes"]["probability_Y"],
            "decision_tree": models["decision_tree"]["probability_Y"],
        },
    }


class Handler(BaseHTTPRequestHandler):
    def send_body(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in SECURITY_HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, payload):
        self.send_body(status, json.dumps(payload, allow_nan=False).encode(), "application/json")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self.send_json(200, {"status": "ok"})
        elif path in PAGES:
            file_name, content_type = PAGES[path]
            self.send_body(200, (ROOT / "ui" / file_name).read_bytes(), content_type)
        else:
            self.send_json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/api/evaluate":
            self.send_json(404, {"error": "Not found"})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Content-Type must be application/json"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY_BYTES:
                raise ValueError("Invalid request size")
            values = json.loads(self.rfile.read(length))
            if not isinstance(values, dict):
                raise ValueError("Request body must be a JSON object")
            result = predict(self.server.bundle, Application(**values))
            self.send_json(200, public_result(result))
        except (ValueError, TypeError, OverflowError) as error:
            self.send_json(400, {"error": str(error)})


def main():
    model_path = OUTPUT / "model.joblib"
    bundle = joblib.load(model_path) if model_path.exists() else train(DATA, OUTPUT)
    host = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    port = int(os.environ.get("PORT", "8765"))
    with ThreadingHTTPServer((host, port), Handler) as server:
        server.bundle = bundle
        print(f"Loan eligibility app listening on http://{host}:{port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
