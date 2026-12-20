import shutil
from pathlib import Path

# 1. Paths
bundle_path = Path(r"C:\Users\bindh\OneDrive\Desktop\project\xrisk\frontend\dist\app.bundle.js")
css_path = Path(r"C:\Users\bindh\OneDrive\Desktop\project\xrisk\frontend\src\styles\index.css")
artifact_dir = Path(r"C:\Users\bindh\.gemini\antigravity\brain\8f806e5b-88f6-4301-85bc-c287d6206fa6")
browser_shots_dir = Path(r"C:\Users\bindh\.gemini\antigravity\brain\e9582e32-aa7b-4f36-8005-88878a8a1ad8\browser_sandbox\screenshots")

# 2. Copy QA Screenshots to artifact dir
shots_mapping = {
    "step_10_shot_1.png": "screen_step2_healthcare_workspace_dr_aoi.png",
    "step_14_shot_1.png": "screen_step3_healthcare_result_verified_card.png",
    "step_18_shot_1.png": "screen_step2_agriculture_workspace_hana.png",
    "step_20_shot_1.png": "screen_step2_finance_workspace_vance.png",
    "step_22_shot_1.png": "screen_step2_cybersecurity_workspace_kaelen.png",
    "step_24_shot_1.png": "screen_step2_responsive_768px_form.png",
    "step_24_shot_2.png": "screen_step2_responsive_768px_companion_stacked.png",
}

for src_name, dst_name in shots_mapping.items():
    src_file = browser_shots_dir / src_name
    if src_file.is_file():
        dst_file = artifact_dir / dst_name
        shutil.copy2(src_file, dst_file)
        print(f"Copied {src_name} -> {dst_name} ({dst_file.stat().st_size} bytes)")
    else:
        print(f"WARNING: Source file {src_file} not found")

# 3. Polish CSS
css = css_path.read_text(encoding="utf-8")

# Fix 1: .xr-wizard-step-done contrast
old_step_done = """.xr-wizard-step-done {
  background: #f0fdf4 !important;
  border-color: #86efac !important;
}"""

new_step_done = """.xr-wizard-step-done {
  background: rgba(22, 101, 52, 0.28) !important;
  border-color: rgba(34, 197, 94, 0.5) !important;
}
.xr-wizard-step-done .xr-wizard-step-label {
  color: #86efac !important;
}
.xr-wizard-step-done .xr-wizard-step-sub {
  color: #bbf7d0 !important;
}"""

if old_step_done in css:
    css = css.replace(old_step_done, new_step_done, 1)
    print("Fixed .xr-wizard-step-done contrast in index.css")

# Fix 2: .xr-companion-sector-badge background contrast
old_badge_css = """.xr-companion-sector-badge {
  display: inline-flex;
  align-items: center;
  padding: 0.32rem 0.75rem;
  border-radius: 9999px;
  font-size: 0.74rem;
  font-weight: 700;
  border: 1px solid;
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
}"""

new_badge_css = """.xr-companion-sector-badge {
  display: inline-flex;
  align-items: center;
  padding: 0.32rem 0.75rem;
  border-radius: 9999px;
  font-size: 0.74rem;
  font-weight: 700;
  border: 1px solid;
  background: rgba(16, 10, 13, 0.88) !important;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.6);
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
}"""

if old_badge_css in css:
    css = css.replace(old_badge_css, new_badge_css, 1)
    print("Fixed .xr-companion-sector-badge contrast in index.css")

# Fix 4: .xr-specialist-assessment-badge white-space and position
old_ver_badge = """.xr-specialist-assessment-badge {
  position: absolute;
  bottom: -3px;
  right: -3px;
  font-size: 0.65rem;
  font-weight: 800;
  padding: 0.12rem 0.42rem;
  border-radius: 9999px;
  box-shadow: 0 2px 6px rgba(0, 0, 0, 0.6);
  letter-spacing: 0.02em;
}"""

new_ver_badge = """.xr-specialist-assessment-badge {
  position: absolute;
  bottom: -4px;
  right: -6px;
  font-size: 0.65rem;
  font-weight: 800;
  padding: 0.15rem 0.5rem;
  border-radius: 9999px;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.7);
  letter-spacing: 0.02em;
  white-space: nowrap;
  z-index: 2;
}"""

if old_ver_badge in css:
    css = css.replace(old_ver_badge, new_ver_badge, 1)
    print("Fixed .xr-specialist-assessment-badge wrapping in index.css")

css_path.write_text(css, encoding="utf-8")

# 4. Polish JS Bundle: Step 3 adverse class probability & dialogue score text
b_text = bundle_path.read_text(encoding="utf-8")

# Fix 3a: Step 3 adverse class probability lookup
old_risk_prob = """  // Model-Estimated Risk Probability (adverse-class probability for classification)
  let riskProbPct = null;
  if (isCls) {
    if (risk?.risk_percentage !== undefined && risk?.risk_percentage !== null) {
      riskProbPct = Number(Number(risk.risk_percentage).toFixed(1));
    } else if (primary?.probabilities && primary.probabilities["1"] !== undefined) {
      riskProbPct = Number((Number(primary.probabilities["1"]) * 100).toFixed(1));
    }
  }"""

new_risk_prob = """  // Model-Estimated Risk Probability (adverse-class probability for classification)
  let riskProbPct = null;
  if (isCls) {
    if (risk?.risk_percentage !== undefined && risk?.risk_percentage !== null) {
      riskProbPct = Number(Number(risk.risk_percentage).toFixed(1));
    } else if (primary?.probabilities) {
      const adverseKey = Object.keys(primary.probabilities).find(k =>
        String(k) === "1" || String(k).toLowerCase().includes("high") || String(k).toLowerCase().includes("risk") || String(k).toLowerCase().includes("adverse")
      );
      if (adverseKey && primary.probabilities[adverseKey] !== undefined) {
        riskProbPct = Number((Number(primary.probabilities[adverseKey]) * 100).toFixed(1));
      } else if (primary.probabilities["1"] !== undefined) {
        riskProbPct = Number((Number(primary.probabilities["1"]) * 100).toFixed(1));
      }
    }
  }"""

if old_risk_prob in b_text:
    b_text = b_text.replace(old_risk_prob, new_risk_prob, 1)
    print("Fixed Step 3 adverse class probability lookup in app.bundle.js")

# Fix 3b: getAssistantDialogue scoreVal when success
old_success_dialogue = """  if (aState === "success") {
    const primary = s.result?.primary_prediction;
    const cat = primary?.risk_assessment?.category || "Nominal / Low Risk";
    const scoreVal =
      primary?.risk_score !== undefined
        ? Number(primary.risk_score).toFixed(4)
        : primary?.predicted_value !== undefined
        ? String(primary.predicted_value)
        : "N/A";
    return `Nominal Operating State: Evaluated instance indicates stable operating boundaries with score ${scoreVal} (${cat}). All domain parameters remain comfortably within baseline tolerances.`;
  }"""

new_success_dialogue = """  if (aState === "success") {
    const primary = s.result?.primary_prediction;
    const cat = primary?.risk_assessment?.category || "Nominal / Low Risk";
    const scoreStr =
      primary?.risk_assessment?.risk_percentage !== undefined
        ? `estimated risk ${Number(primary.risk_assessment.risk_percentage).toFixed(1)}%`
        : primary?.risk_score !== undefined
        ? `risk score ${Number(primary.risk_score).toFixed(4)}`
        : primary?.predicted_value !== undefined
        ? `predicted value ${primary.predicted_value}`
        : primary?.predicted_class
        ? `class '${primary.predicted_class}'`
        : "nominal indicators";
    return `Nominal Operating State: Evaluated instance indicates stable operating boundaries with ${scoreStr} (${cat}). All domain parameters remain comfortably within baseline tolerances.`;
  }"""

if old_success_dialogue in b_text:
    b_text = b_text.replace(old_success_dialogue, new_success_dialogue, 1)
    print("Fixed success dialogue text in app.bundle.js")

bundle_path.write_text(b_text, encoding="utf-8")
print("Saved all polish changes successfully!")
