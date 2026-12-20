"""
Regression tests for Phase 5B: Professional Select Sector Screen Redesign.

Verifies:
1. All 12 sectors have local, non-empty real-world photographs in public and dist assets,
   plus documented Wikimedia Commons sources and licenses in CREDITS.json.
2. All 12 exact sector names, IDs, default datasets, and specialist assignments (including
   Meera for Agriculture) are preserved in app.bundle.js.
3. Step 1 renders uniform photo cards (`xr-sector-photo-grid`, `xr-sector-photo-card`)
   with graceful SVG fallback handlers and never uses companion portraits on sector cards.
4. Custom upload / public URL workflows and Step 1 -> Step 2 navigation are preserved.
5. `index.css` contains Charcoal x Crimson styling and responsive breakpoints (4/3/2/1 cols).
"""

import json
from pathlib import Path
import re
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = REPO_ROOT / "frontend"
DIST_BUNDLE = FRONTEND_DIR / "dist" / "app.bundle.js"
STYLES_CSS = FRONTEND_DIR / "src" / "styles" / "index.css"
PUBLIC_SECTORS = FRONTEND_DIR / "public" / "assets" / "sectors"
DIST_SECTORS = FRONTEND_DIR / "dist" / "assets" / "sectors"

EXPECTED_SECTORS = [
    ("Healthcare", "healthcare", "healthcare_clinical_risk", "Dr. Ananya"),
    ("Finance & Banking", "finance", "financial_credit_loss", "Arjun"),
    ("Education", "education", "education_dropout_risk", "Kavya"),
    ("Cybersecurity", "cybersecurity", "cybersecurity_intrusion_risk", "Veer"),
    ("Environment & Climate", "environment", "environment_air_quality_index", "Dhara"),
    ("Manufacturing & Industry", "manufacturing", "manufacturing_equipment_failure", "Vikram"),
    ("Agriculture", "agriculture", "agriculture_crop_yield", "Meera"),
    ("Transportation & Logistics", "transportation", "logistics_delivery_delay", "Aditya"),
    ("Energy", "energy", "energy_grid_consumption", "Ishani"),
    ("Retail & E-commerce", "retail", "retail_customer_churn", "Diya"),
    ("Government & Public Services", "government", "government_service_demand", "Rohan"),
    ("Other / Custom", "custom", "custom_general_risk_benchmark", "Aadhya"),
]


@pytest.fixture(scope="module")
def bundle_text():
    return DIST_BUNDLE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def css_text():
    return STYLES_CSS.read_text(encoding="utf-8")


def test_all_12_sector_photographs_staged_and_documented():
    """Verify all 12 real-world sector photographs exist locally and have documented licenses."""
    credits_file = PUBLIC_SECTORS / "CREDITS.json"
    assert credits_file.is_file(), "Missing CREDITS.json sector photograph attribution file"
    credits = json.loads(credits_file.read_text(encoding="utf-8"))
    by_id = {c["sector_id"]: c for c in credits}

    for _, sec_id, _, _ in EXPECTED_SECTORS:
        pub_img = PUBLIC_SECTORS / f"{sec_id}.jpg"
        dist_img = DIST_SECTORS / f"{sec_id}.jpg"
        assert pub_img.is_file(), f"Missing public sector photograph: {pub_img}"
        assert dist_img.is_file(), f"Missing dist sector photograph: {dist_img}"
        assert pub_img.stat().st_size > 40_000, f"Sector photo {pub_img} unexpectedly small"
        assert dist_img.stat().st_size > 40_000, f"Sector photo {dist_img} unexpectedly small"
        assert sec_id in by_id, f"Sector {sec_id} missing from CREDITS.json"
        assert by_id[sec_id]["source_url"].startswith("https://"), "Invalid source URL"
        assert by_id[sec_id]["license"], "License must be documented"


def test_all_12_sectors_and_mappings_preserved_in_bundle(bundle_text):
    """Verify exact 12 sector names, image paths, dataset mappings, and specialist links."""
    for sec_name, sec_id, dataset_id, specialist in EXPECTED_SECTORS:
        assert f'"{sec_name}"' in bundle_text
        assert f'sectorId: "{sec_id}"' in bundle_text
        assert f'image: "/assets/sectors/{sec_id}.jpg"' in bundle_text
        assert f'defaultDatasetId: "{dataset_id}"' in bundle_text
        assert specialist in bundle_text


def test_step1_photo_cards_markup_and_graceful_fallback(bundle_text):
    """Verify Step 1 uses uniform photo cards with graceful fallback and no companion portraits."""
    step1_match = re.search(
        r"const sectorCardsHtml = ALL_12_SECTORS\.map\(.*?\)\.join\(\"\"\);",
        bundle_text,
        re.DOTALL,
    )
    assert step1_match is not None
    card_template = step1_match.group(0)

    assert "xr-sector-photo-card" in card_template
    assert "xr-sector-card-media" in card_template
    assert "xr-sector-card-img" in card_template
    assert "xr-sector-card-fallback" in card_template
    assert "onerror=" in card_template
    assert "/assets/assistants/" not in card_template
    assert "xr-sector-photo-grid" in bundle_text


def test_step1_navigation_and_custom_dataset_preservation(bundle_text):
    """Verify Step 1 preserves custom CSV upload/URL state and both Step 2 CTA buttons."""
    assert "xr-goto-step2-btn" in bundle_text
    assert "xr-goto-step2-top-btn" in bundle_text
    assert 'data-source-mode="library"' in bundle_text
    assert 'data-source-mode="upload"' in bundle_text
    assert 'data-source-mode="url"' in bundle_text
    assert "data-wizard-sector-card" in bundle_text


def test_phase5b_css_charcoal_crimson_and_responsive_grid(css_text):
    """Verify Phase 5B CSS uses Charcoal x Crimson tokens, uniform aspect ratios, and responsive grid."""
    assert ".xr-sector-explorer-grid.xr-sector-photo-grid" in css_text
    assert "grid-template-columns: repeat(4, minmax(0, 1fr))" in css_text
    assert "@media (max-width: 1240px)" in css_text
    assert "@media (max-width: 900px)" in css_text
    assert "@media (max-width: 580px)" in css_text
    assert "aspect-ratio: 16 / 10;" in css_text
    assert ".xr-sector-tile.xr-sector-photo-card.xr-sector-tile-active" in css_text
    assert "#E11D48" in css_text
    assert "#180F14" in css_text
    assert "#21151B" in css_text
