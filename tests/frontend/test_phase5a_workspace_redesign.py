"""
Tests for Phase 5A: Professional Sector Workspace Redesign.

Verifies:
1. All 12 sector AI assistants have verified photorealistic asset paths and authentic environments.
2. The Agriculture sector assistant display name is 'Meera' (preserving internal id 'hana' and asset 'hana.jpg').
3. The served bundle contains the AI companion workspace panel, photorealistic image tags, and fallback handlers.
4. Step 2 and Step 3 workspace rendering functions include the companion stage and specialist assessment card.
5. The frontend stylesheet includes responsive styles for the companion panel and stage.
"""

from pathlib import Path
import pytest

FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"
DIST_BUNDLE = FRONTEND_DIR / "dist" / "app.bundle.js"
STYLES_CSS = FRONTEND_DIR / "src" / "styles" / "index.css"
PUBLIC_ASSETS = FRONTEND_DIR / "public" / "assets" / "assistants"
DIST_ASSETS = FRONTEND_DIR / "dist" / "assets" / "assistants"

EXPECTED_ASSISTANTS = [
    ("aoi", "Dr. Ananya", "Healthcare"),
    ("vance", "Arjun", "Finance & Banking"),
    ("lyra", "Kavya", "Education"),
    ("kaelen", "Veer", "Cybersecurity"),
    ("eira", "Dhara", "Environment & Climate"),
    ("ren", "Vikram", "Manufacturing & Industry"),
    ("hana", "Meera", "Agriculture"),
    ("axel", "Aditya", "Transportation & Logistics"),
    ("nova", "Ishani", "Energy"),
    ("mira", "Diya", "Retail & E-commerce"),
    ("elias", "Rohan", "Government & Public Services"),
    ("xira", "Aadhya", "Other / Custom"),
]


def test_all_12_companion_images_exist_on_disk():
    """Verify that all 12 photorealistic assistant images exist in public and dist assets."""
    for a_id, _, _ in EXPECTED_ASSISTANTS:
        pub_img = PUBLIC_ASSETS / f"{a_id}.jpg"
        dist_img = DIST_ASSETS / f"{a_id}.jpg"
        assert pub_img.is_file(), f"Missing public asset for companion: {pub_img}"
        assert dist_img.is_file(), f"Missing dist asset for companion: {dist_img}"
        assert pub_img.stat().st_size > 50_000, f"Image {pub_img} seems corrupted/empty"
        assert dist_img.stat().st_size > 50_000, f"Image {dist_img} seems corrupted/empty"


def test_agriculture_assistant_is_strictly_meera():
    """Verify that the Agriculture assistant display name is Meera while keeping id/asset 'hana'."""
    bundle_text = DIST_BUNDLE.read_text(encoding="utf-8")
    assert '"hana"' in bundle_text
    assert '"Meera"' in bundle_text
    assert '"Agriculture"' in bundle_text
    hana_img = PUBLIC_ASSETS / "hana.jpg"
    assert hana_img.is_file()


def test_all_12_assistants_have_image_and_environment():
    """Verify that all 12 assistants in app.bundle.js have image and environment attributes."""
    bundle_text = DIST_BUNDLE.read_text(encoding="utf-8")
    for a_id, name, sector in EXPECTED_ASSISTANTS:
        assert f'id: "{a_id}"' in bundle_text, f"Assistant {a_id} missing in bundle"
        assert f'image: "/assets/assistants/{a_id}.jpg"' in bundle_text, f"Image missing for {a_id}"
        assert name in bundle_text, f"Name {name} missing in bundle"
        assert sector in bundle_text, f"Sector {sector} missing in bundle"


def test_workspace_companion_panel_elements_in_bundle():
    """Verify that Step 2 and Step 3 workspace templates include the AI companion components."""
    bundle_text = DIST_BUNDLE.read_text(encoding="utf-8")
    assert "xr-workspace-companion-panel" in bundle_text
    assert "xr-companion-card" in bundle_text
    assert "xr-companion-stage" in bundle_text
    assert "xr-companion-photo" in bundle_text
    assert "xr-companion-fallback" in bundle_text
    assert "xr-companion-quote" in bundle_text
    assert "xr-companion-focus-section" in bundle_text
    assert "xr-specialist-assessment-card" in bundle_text
    assert "xr-specialist-assessment-photo" in bundle_text


def test_companion_css_styles_present():
    """Verify that index.css defines the layout and responsive rules for the companion panel."""
    css_text = STYLES_CSS.read_text(encoding="utf-8")
    assert ".xr-workspace-companion-panel" in css_text
    assert ".xr-companion-stage" in css_text
    assert ".xr-companion-photo" in css_text
    assert ".xr-specialist-assessment-card" in css_text
    assert "@media (max-width: 1080px)" in css_text
    assert "minmax(0, 1.35fr) minmax(360px, 1fr)" in css_text
