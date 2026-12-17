"""HTTP server for the loan eligibility web app (local and Render)."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os

import joblib
import psycopg
from psycopg_pool import PoolTimeout

from main import DATA, OUTPUT, ROOT, Application, predict, train
from storage import Store, load_env_file

log = logging.getLogger("web")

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


DETAIL_TEXT = {"name": 80, "phone": 20, "purpose": 20}
DETAIL_NUMBERS = ("existing_emi", "interest_rate")


def clean_details(raw):
    """Keep only known optional fields, with bounded lengths and finite numbers."""
    if not isinstance(raw, dict):
        return None
    details = {}
    for key, limit in DETAIL_TEXT.items():
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            details[key] = value.strip()[:limit]
    for key in DETAIL_NUMBERS:
        value = raw.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < 1e12:
            details[key] = value
    return details or None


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
            raw_details = values.pop("details", None)
            consent = values.pop("consent", False) is True
            application = Application(**values)
            response = public_result(predict(self.server.bundle, application))
        except (ValueError, TypeError, OverflowError) as error:
            self.send_json(400, {"error": str(error)})
            return
        response["saved"] = self.save(values, clean_details(raw_details) if consent else None, response)
        self.send_json(200, response)

    def save(self, inputs, details, result):
        store = getattr(self.server, "store", None)
        if store is None:
            return False
        try:
            store.save(inputs, details, result)
            return True
        except (psycopg.Error, PoolTimeout):
            log.exception("Could not save assessment")
            return False


def open_store():
    load_env_file(ROOT / ".env.local")
    store = Store.from_env()
    if store is None:
        log.warning("DATABASE_URL is not set. Assessments will not be saved.")
        return None
    try:
        store.init()
    except (psycopg.Error, PoolTimeout):
        log.exception("Could not connect to the database. Assessments will not be saved.")
        store.close()
        return None
    log.info("Saving assessments to Postgres.")
    return store


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    model_path = OUTPUT / "model.joblib"
    bundle = joblib.load(model_path) if model_path.exists() else train(DATA, OUTPUT)
    store = open_store()
    host = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    port = int(os.environ.get("PORT", "8765"))
    with ThreadingHTTPServer((host, port), Handler) as server:
        server.bundle = bundle
        server.store = store
        print(f"Loan eligibility app listening on http://{host}:{port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if store:
                store.close()


if __name__ == "__main__":
    main()
