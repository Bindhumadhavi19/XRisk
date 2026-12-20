"""
Upgrade 1 — Indian Identity & Localization Verification Suite.

Verifies:
1. All 12 AI companion display names use the approved Indian names
   (preserving internal IDs and image paths `/assets/assistants/<id>.jpg`).
2. Zero stale legacy companion names remain in user-facing UI bundles or React sources.
3. Indian regional formatting (`en-IN` number grouping, `₹` INR strictly for INR monetary contexts,
   `DD-MM-YYYY` dates, 12-hour `AM/PM` times) is properly wired in `localeFormatters.js`,
   `app.bundle.js`, `build_dist.py`, and React source components.
4. Non-monetary regression outputs, USD datasets (`financial_credit_loss`), risk probabilities,
   and percentages are NEVER converted into `₹`, and unintended fallback `"USD"` strings are removed.
"""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = REPO_ROOT / "frontend"
DIST_BUNDLE = FRONTEND_DIR / "dist" / "app.bundle.js"
LOCALE_FORMATTERS = FRONTEND_DIR / "src" / "utils" / "localeFormatters.js"
BUILD_DIST = FRONTEND_DIR / "build_dist.py"
STYLES_CSS = FRONTEND_DIR / "src" / "styles" / "index.css"

EXPECTED_INDIAN_COMPANIONS = [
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

LEGACY_NAMES_TO_REMOVE = [
    "Dr. Aoi",
    "Vance",
    "Lyra",
    "Kaelen",
    "Eira",
    "Ren",
    "Hana",
    "Axel",
    "Nova",
    "Mira",
    "Elias",
    "Xira",
    "Dr. Jordan Patel",
    "analyst@organization.org",
]


def test_all_12_indian_companion_names_in_bundle():
    bundle_text = DIST_BUNDLE.read_text(encoding="utf-8")
    for a_id, name, sector in EXPECTED_INDIAN_COMPANIONS:
        assert f'id: "{a_id}"' in bundle_text
        assert f'name: "{name}"' in bundle_text
        assert f'sector: "{sector}"' in bundle_text
        assert f'image: "/assets/assistants/{a_id}.jpg"' in bundle_text

    # Specific mandatory mappings from Upgrade 1
    assert re.search(r'id:\s*"hana"[\s\S]{0,120}?name:\s*"Meera"', bundle_text)
    assert re.search(r'id:\s*"xira"[\s\S]{0,120}?name:\s*"Aadhya"', bundle_text)
    assert 'matchedAssistant ? matchedAssistant.name : "Aadhya"' in bundle_text


def test_zero_stale_companion_names_or_western_placeholders():
    targets = [
        DIST_BUNDLE,
        FRONTEND_DIR / "src" / "App.jsx",
        *(FRONTEND_DIR / "src" / "components").glob("*.jsx"),
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for stale in LEGACY_NAMES_TO_REMOVE:
            pattern = r'(?<![A-Za-z0-9_])' + re.escape(stale) + r'(?![A-Za-z0-9_])'
            matches = re.findall(pattern, text)
            assert not matches, f"Found stale reference {stale!r} in {path.name}"


def test_indian_locale_formatters_and_non_inr_safeguards():
    locale_text = LOCALE_FORMATTERS.read_text(encoding="utf-8")
    bundle_text = DIST_BUNDLE.read_text(encoding="utf-8")
    build_text = BUILD_DIST.read_text(encoding="utf-8")

    assert 'Intl.NumberFormat("en-IN"' in locale_text
    assert 'currency: "INR"' in locale_text
    assert "formatIndianNumber" in locale_text
    assert "formatInrCurrency" in locale_text
    assert "isInrMonetaryUnit" in locale_text
    assert "formatLocalizedRegressionOutput" in locale_text
    assert "formatIndianDate" in locale_text
    assert "formatIndianTime12Hour" in locale_text
    assert "formatIndianDateTime" in locale_text
    assert "${dd}-${mm}-${yyyy}" in locale_text
    assert 'hours24 >= 12 ? "PM" : "AM"' in locale_text

    # Non-INR safeguard: non-empty non-INR units (like "USD" or "tonnes/ha") return false
    assert 'if (u === "inr" || u === "₹" || u === "rs" || u === "rupee" || u === "rupees")' in locale_text
    assert "if (u) {\n    return false;\n  }" in locale_text

    # Ensure bundle, build script, and JSX use the utilities and removed unintended USD fallbacks
    assert "localeFormatters.js" in build_text
    assert "/src/utils/localeFormatters.js" in bundle_text
    assert '|| "USD"' not in bundle_text
    results_summary = (FRONTEND_DIR / "src" / "components" / "ResultsSummary.jsx").read_text(encoding="utf-8")
    assert '|| "USD"' not in results_summary
    assert 'placeholder="Dr. Ananya Sharma"' in bundle_text
    assert 'placeholder="ananya.sharma@xrisk-india.in"' in bundle_text

    for jsx_rel in [
        "src/App.jsx",
        "src/components/DatasetLibrary.jsx",
        "src/components/DatasetUploader.jsx",
        "src/components/ExplainabilityPanel.jsx",
    ]:
        jsx_text = (FRONTEND_DIR / jsx_rel).read_text(encoding="utf-8")
        assert "localeFormatters" in jsx_text


def test_usd_dataset_units_preserved_and_charcoal_crimson_intact():
    css_text = STYLES_CSS.read_text(encoding="utf-8")
    assert "#E11D48" in css_text
    assert "#180F14" in css_text
    assert "#21151B" in css_text

    risk_mapping = (REPO_ROOT / "backend" / "app" / "ml" / "risk_mapping.py").read_text(encoding="utf-8")
    assert '"units": "USD"' in risk_mapping
