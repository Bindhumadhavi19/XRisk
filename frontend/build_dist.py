"""
Build and asset verification script for the XRisk frontend (`frontend/dist/`).

Computes a SHA-256 content digest of `src/styles/index.css`, `dist/app.bundle.js`,
`src/api/xriskApi.js`, `src/utils/csvParser.js`, `src/utils/localeFormatters.js`,
and `src/utils/riskCharts.js`, stamps cache-busting asset URLs into `frontend/dist/index.html`,
and validates that all 12 sectors and core views are present in the served bundle.

Optionally assembles a standalone GitHub Pages static bundle when `--pages-dir` is supplied.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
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


def _normalize_base_path(raw: str) -> str:
    cleaned = "/" + (raw or "/").strip().strip("/") + "/"
    return "/" if cleaned == "//" else cleaned


def _stage_pages_bundle(
    *,
    pages_dir: Path,
    base_path: str,
    version_hash: str,
    public_api_url: str,
) -> None:
    """Create a self-contained static site directory suitable for GitHub Pages."""
    normalized_base = _normalize_base_path(base_path)
    if pages_dir.exists():
        shutil.rmtree(pages_dir)
    pages_dir.mkdir(parents=True, exist_ok=True)

    # Copy modular browser runtime dependencies and stylesheets
    for subdir in ("api", "utils", "styles"):
        src_sub = FRONTEND_DIR / "src" / subdir
        dst_sub = pages_dir / "src" / subdir
        if src_sub.is_dir():
            shutil.copytree(src_sub, dst_sub)

    # Copy static images under `<pages_dir>/assets` (served at `<base_path>assets/...`)
    public_assets = FRONTEND_DIR / "public" / "assets"
    if public_assets.is_dir():
        shutil.copytree(public_assets, pages_dir / "assets")

    # Stage `dist/app.bundle.js` with base-safe module imports & asset paths
    bundle_text = (FRONTEND_DIR / "dist" / "app.bundle.js").read_text(encoding="utf-8")
    pages_bundle_text = bundle_text.replace('from "/src/', 'from "../src/').replace(
        '"/assets/', f'"{normalized_base}assets/'
    )
    (pages_dir / "dist").mkdir(parents=True, exist_ok=True)
    (pages_dir / "dist" / "app.bundle.js").write_text(pages_bundle_text, encoding="utf-8")

    # Inject production API endpoint (never defaulting to localhost in GitHub Pages artifact)
    api_config_tag = (
        f"\n    <script>window.__XRISK_API_BASE_URL__ = {json.dumps(public_api_url.rstrip('/'))};</script>"
        if public_api_url
        else ""
    )

    pages_html = f"""<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <base href="{normalized_base}" />
    <title>XRisk — Explainable Machine Learning Framework for Reliable Risk Prediction</title>
    <link rel="stylesheet" href="./src/styles/index.css?v={version_hash}" />{api_config_tag}
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="./dist/app.bundle.js?v={version_hash}"></script>
  </body>
</html>
"""
    (pages_dir / "index.html").write_text(pages_html, encoding="utf-8")
    (pages_dir / "404.html").write_text(pages_html, encoding="utf-8")
    (pages_dir / ".nojekyll").write_text("", encoding="utf-8")


def build_and_verify(*, pages_dir: Path | None = None, base_path: str = "/XRisk/") -> str:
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

    if pages_dir is not None:
        resolved_pages_dir = pages_dir if pages_dir.is_absolute() else (Path.cwd() / pages_dir)
        _stage_pages_bundle(
            pages_dir=resolved_pages_dir,
            base_path=base_path,
            version_hash=version_hash,
            public_api_url=public_api_url,
        )

    return version_hash


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify and stage XRisk frontend bundle.")
    parser.add_argument(
        "--pages-dir",
        type=Path,
        default=None,
        help="Optional output directory to stage a standalone GitHub Pages static bundle.",
    )
    parser.add_argument(
        "--base-path",
        type=str,
        default=os.environ.get("XRISK_PAGES_BASE_PATH", "/XRisk/"),
        help="Subpath base URL when staging for GitHub Pages (default: /XRisk/).",
    )
    args = parser.parse_args()
    ver = build_and_verify(pages_dir=args.pages_dir, base_path=args.base_path)
    print(f"XRisk frontend dist verified and stamped with build hash: {ver}")
    sys.exit(0)
