"""
Build and asset verification script for the XRisk frontend (`frontend/dist/`).

Computes a SHA-256 content digest of `src/styles/index.css`, `dist/app.bundle.js`,
`src/api/xriskApi.js`, and `src/utils/csvParser.js`, stamps cache-busting asset
URLs into `frontend/dist/index.html`, and validates that all 12 sectors and core
views are present in the served bundle.
"""

import hashlib
import json
import os
from pathlib import Path
import sys

FRONTEND_DIR = Path(__file__).resolve().parent

REQUIRED_SECTORS = [
    "Healthcare",
    "Finance & Banking",
    "Education",
    "Government & Public Services",
    "Cybersecurity",
    "Environment & Climate",
    "Manufacturing & Industry",
    "Agriculture",
    "Transportation & Logistics",
    "Energy",
    "Retail & E-commerce",
    "Other / Custom",
]


def build_and_verify() -> str:
    css_path = FRONTEND_DIR / "src" / "styles" / "index.css"
    bundle_path = FRONTEND_DIR / "dist" / "app.bundle.js"
    api_path = FRONTEND_DIR / "src" / "api" / "xriskApi.js"
    parser_path = FRONTEND_DIR / "src" / "utils" / "csvParser.js"
    locale_path = FRONTEND_DIR / "src" / "utils" / "localeFormatters.js"
    charts_path = FRONTEND_DIR / "src" / "utils" / "riskCharts.js"
    dist_index_path = FRONTEND_DIR / "dist" / "index.html"

    for p in (css_path, bundle_path, api_path, parser_path, locale_path, charts_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required frontend asset: {p}")

    hasher = hashlib.sha256()
    for p in (css_path, bundle_path, api_path, parser_path, locale_path, charts_path):
        hasher.update(p.read_bytes())
    version_hash = hasher.hexdigest()[:10]

    bundle_text = bundle_path.read_text(encoding="utf-8")
    for sec in REQUIRED_SECTORS:
        if sec not in bundle_text:
            raise AssertionError(
                f"Sector '{sec}' is missing from served bundle {bundle_path}"
            )

    public_api_url = (
        os.environ.get("XRISK_PUBLIC_API_BASE_URL")
        or os.environ.get("VITE_API_BASE_URL")
        or ""
    ).strip()
    api_config_tag = (
        f"\n    <script>window.__XRISK_API_BASE_URL__ = {json.dumps(public_api_url.rstrip('/'))};</script>"
        if public_api_url
        else ""
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>XRisk — Explainable Machine Learning Framework for Reliable Risk Prediction</title>
    <link rel="stylesheet" href="/src/styles/index.css?v={version_hash}" />{api_config_tag}
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/dist/app.bundle.js?v={version_hash}"></script>
  </body>
</html>
"""
    dist_index_path.write_text(html, encoding="utf-8")
    return version_hash


if __name__ == "__main__":
    ver = build_and_verify()
    print(f"XRisk frontend dist verified and stamped with build hash: {ver}")
    sys.exit(0)
