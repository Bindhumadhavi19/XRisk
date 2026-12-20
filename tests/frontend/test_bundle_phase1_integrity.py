"""
Automated verification of frontend/dist/app.bundle.js for Phase 1 Explainability remediation:
1. No hardcoded pMed = 5.1
2. No hardcoded 92.4% confidence fallbacks
3. R² never used for individual prediction confidence
4. Observed positive rate used in calibration mapping
5. Range / bin_start handled in residual histogram
6. evaluation_details.risk_distribution read with spaced and slug keys
"""
from pathlib import Path
import re
import pytest

BUNDLE_PATH = Path(__file__).resolve().parents[2] / "frontend" / "dist" / "app.bundle.js"


@pytest.fixture(scope="module")
def bundle_text():
    assert BUNDLE_PATH.exists(), f"app.bundle.js not found at {BUNDLE_PATH}"
    return BUNDLE_PATH.read_text(encoding="utf-8")


def test_no_hardcoded_pmed(bundle_text):
    assert "pMed = 5.1" not in bundle_text
    assert "pMed" not in bundle_text


def test_no_hardcoded_92_4_confidence_fallback(bundle_text):
    assert "let confidencePct = 92.4" not in bundle_text
    assert 'let confStr = "92.4%"' not in bundle_text


def test_no_r2_in_confidence_calculations(bundle_text):
    # Ensure r2 is never mapped to confidencePct or confStr
    assert not re.search(r"confidencePct\s*=.*r2", bundle_text)
    assert not re.search(r"confStr\s*=.*r2", bundle_text)


def test_model_estimated_risk_probability_label_present(bundle_text):
    assert "Model-Estimated Risk Probability" in bundle_text


def test_calibration_reads_observed_positive_rate(bundle_text):
    assert "observed_positive_rate" in bundle_text


def test_residual_histogram_reads_range(bundle_text):
    assert "rangeLabel" in bundle_text or "b.range" in bundle_text


def test_risk_distribution_reads_evaluation_details(bundle_text):
    assert "evaluation_details?.risk_distribution" in bundle_text
    assert "NO_RISK" in bundle_text
    assert "LOW_RISK" in bundle_text
    assert "MODERATE_RISK" in bundle_text
    assert "HIGH_RISK" in bundle_text
