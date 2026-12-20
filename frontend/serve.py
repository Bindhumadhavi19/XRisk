"""
Frontend development & demonstration server for XRisk (`http://127.0.0.1:5173`).

Serves the XRisk frontend SPA (`frontend/dist/index.html` and `/dist/app.bundle.js`),
injects `window.__XRISK_API_BASE_URL__` (defaulting to `http://127.0.0.1:5000/api/v1`),
and sets `Cache-Control: no-store, no-cache, must-revalidate` headers so browser
refreshes always render the latest CSS and JS assets immediately.
"""

import http.server
import json
import os
from pathlib import Path
import socketserver

FRONTEND_DIR = Path(__file__).resolve().parent
PORT = int(os.environ.get("FRONTEND_PORT", "5173"))
API_BASE_URL = os.environ.get("VITE_API_BASE_URL", "http://127.0.0.1:5000/api/v1")


class XRiskFrontendHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    def end_headers(self):
        self.send_header(
            "Cache-Control", "no-store, no-cache, must-revalidate, max-age=0"
        )
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def do_GET(self):
        clean_path = self.path.split("?", 1)[0]
        if clean_path.startswith("/assets/"):
            clean_path = "/public" + clean_path
            self.path = clean_path + (f"?{self.path.split('?', 1)[1]}" if "?" in self.path else "")
        if clean_path in ("/", "/index.html"):
            dist_index = FRONTEND_DIR / "dist" / "index.html"
            html = dist_index.read_text(encoding="utf-8")
            config_script = (
                f"<script>window.__XRISK_API_BASE_URL__ = {json.dumps(API_BASE_URL)};</script>"
            )
            html = html.replace("</head>", f"  {config_script}\n  </head>", 1)
            encoded = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            return
        super().do_GET()


if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", PORT), XRiskFrontendHandler) as httpd:
        print(f"XRisk Enterprise Frontend running at http://127.0.0.1:{PORT}")
        print(f"Connected to Flask API Base URL:     {API_BASE_URL}")
        httpd.serve_forever()
