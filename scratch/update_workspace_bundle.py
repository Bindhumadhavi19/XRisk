import re
from pathlib import Path

bundle_path = Path(r"C:\Users\bindh\OneDrive\Desktop\project\xrisk\frontend\dist\app.bundle.js")
text = bundle_path.read_text(encoding="utf-8")

# 1. Update minimized HUD dock avatar
old_hud_min = """          <div class="xr-assistant-avatar-thumb" style="border-color:${assistant.theme}">
            ${assistant.avatarSvg}
          </div>"""

new_hud_min = """          <div class="xr-assistant-avatar-thumb" style="border-color:${assistant.theme}">
            <img src="${assistant.image || `/assets/assistants/${assistant.id}.jpg`}" alt="${escapeHtml(assistant.name)}" class="xr-assistant-photo-thumb" onerror="this.style.display='none'; if(this.nextElementSibling) this.nextElementSibling.style.display='block';" />
            <div style="display:none;width:100%;height:100%">${assistant.avatarSvg}</div>
          </div>"""

if old_hud_min in text:
    text = text.replace(old_hud_min, new_hud_min, 1)
    print("Updated minimized HUD dock avatar")
else:
    print("WARNING: old_hud_min not found")

# 2. Update expanded HUD dock avatar
old_hud_exp = """        <!-- Holographic Avatar Container -->
        <div class="xr-assistant-avatar-box" style="border-color:${assistant.theme}; box-shadow: 0 0 24px ${assistant.theme}33;">
          <div class="xr-assistant-avatar-svg-wrap">
            ${assistant.avatarSvg}
          </div>
          <div class="xr-assistant-status-ring" style="border-color:${statusInfo.color}55;"></div>
        </div>"""

new_hud_exp = """        <!-- Holographic Avatar Container -->
        <div class="xr-assistant-avatar-box" style="border-color:${assistant.theme}; box-shadow: 0 0 24px ${assistant.theme}33;">
          <div class="xr-assistant-avatar-svg-wrap">
            <img src="${assistant.image || `/assets/assistants/${assistant.id}.jpg`}" alt="${escapeHtml(assistant.name)}" class="xr-assistant-photo" onerror="this.style.display='none'; if(this.nextElementSibling) this.nextElementSibling.style.display='block';" />
            <div style="display:none;width:100%;height:100%">${assistant.avatarSvg}</div>
          </div>
          <div class="xr-assistant-status-ring" style="border-color:${statusInfo.color}55;"></div>
        </div>"""

if old_hud_exp in text:
    text = text.replace(old_hud_exp, new_hud_exp, 1)
    print("Updated expanded HUD dock avatar")
else:
    print("WARNING: old_hud_exp not found")

# 3. Update roster modal avatar
old_roster_av = """                  <div class="xr-roster-avatar-wrap" style="border-color:${a.theme}">
                    ${a.avatarSvg}
                  </div>"""

new_roster_av = """                  <div class="xr-roster-avatar-wrap" style="border-color:${a.theme}">
                    <img src="${a.image || `/assets/assistants/${a.id}.jpg`}" alt="${escapeHtml(a.name)}" class="xr-roster-avatar-img" onerror="this.style.display='none'; if(this.nextElementSibling) this.nextElementSibling.style.display='block';" />
                    <div style="display:none;width:100%;height:100%">${a.avatarSvg}</div>
                  </div>"""

if old_roster_av in text:
    text = text.replace(old_roster_av, new_roster_av, 1)
    print("Updated roster modal avatar")
else:
    print("WARNING: old_roster_av not found")

# 4. Update sidebar assistant mini bar
old_sidebar_av = """            <div style="width:32px;height:32px;min-width:32px;border-radius:50%;border:1.5px solid ${getActiveAssistant(state).theme};overflow:hidden">
              ${getActiveAssistant(state).avatarSvg}
            </div>"""

new_sidebar_av = """            <div style="width:32px;height:32px;min-width:32px;border-radius:50%;border:1.5px solid ${getActiveAssistant(state).theme};overflow:hidden">
              <img src="${getActiveAssistant(state).image || `/assets/assistants/${getActiveAssistant(state).id}.jpg`}" alt="${escapeHtml(getActiveAssistant(state).name)}" style="width:100%;height:100%;object-fit:cover" onerror="this.style.display='none'; if(this.nextElementSibling) this.nextElementSibling.style.display='block';" />
              <div style="display:none;width:100%;height:100%">${getActiveAssistant(state).avatarSvg}</div>
            </div>"""

if old_sidebar_av in text:
    text = text.replace(old_sidebar_av, new_sidebar_av, 1)
    print("Updated sidebar assistant avatar")
else:
    print("WARNING: old_sidebar_av not found")

# 5. Update Step 2: replace right column sector badge with AI Companion Workspace Panel
# First find where assistant is obtained in activeStep === 2
step2_start = '  if (activeStep === 2) {\n    const curSec = state.selectedSectorForUpload || "Healthcare";\n    const motto = SECTOR_MOTTOS[curSec] || "AI for a Safer, Smarter Tomorrow.";\n    const info = SECTOR_INFO[curSec] || SECTOR_INFO["Other / Custom"];'
step2_start_new = '  if (activeStep === 2) {\n    const curSec = state.selectedSectorForUpload || "Healthcare";\n    const motto = SECTOR_MOTTOS[curSec] || "AI for a Safer, Smarter Tomorrow.";\n    const info = SECTOR_INFO[curSec] || SECTOR_INFO["Other / Custom"];\n    const assistant = getActiveAssistant(state);'

if step2_start in text:
    text = text.replace(step2_start, step2_start_new, 1)
    print("Updated Step 2 header with assistant")
else:
    print("WARNING: step2_start not found")

old_step2_badge = """            <!-- Right Side Sector Illustration Badge (Screen 6) -->
            <div class="xr-sector-accent-badge">
              <div class="xr-sector-badge-circle">
                ${info.icon}
              </div>
              <div class="xr-sector-badge-motto">
                "${escapeHtml(motto)}"
              </div>
              <div style="font-size:0.78rem;color:var(--xr-muted);line-height:1.4">
                Model fits strictly on the training partition and executes transparent feature explanation for this profile.
              </div>
            </div>"""

new_step2_companion = """            <!-- Right Side AI Companion Workspace Panel (~35-40% width) -->
            <aside class="xr-workspace-companion-panel" aria-label="Sector AI Companion Workspace">
              <div class="xr-companion-card" style="border-top: 3px solid ${assistant.theme};">
                <!-- Companion Environment & Photo Stage -->
                <div class="xr-companion-stage">
                  <img
                    src="${assistant.image || `/assets/assistants/${assistant.id}.jpg`}"
                    alt="${escapeHtml(assistant.name)} in ${escapeHtml(assistant.environment || curSec)}"
                    class="xr-companion-photo"
                    onerror="this.style.display='none'; if(this.nextElementSibling) this.nextElementSibling.style.display='flex';"
                  />
                  <div class="xr-companion-fallback" style="display:none;">
                    ${assistant.avatarSvg}
                  </div>
                  <div class="xr-companion-stage-scrim"></div>

                  <!-- Floating Top Status and Sector Pill -->
                  <div class="xr-companion-top-badges">
                    <span class="xr-companion-live-status">
                      <span class="xr-companion-pulse" style="background:${assistant.theme};box-shadow:0 0 10px ${assistant.theme}"></span>
                      Active AI Specialist
                    </span>
                    <span class="xr-companion-sector-badge" style="border-color:${assistant.theme}60;background:${assistant.badgeBg || 'rgba(225,29,72,0.15)'};color:${assistant.theme};">
                      ${escapeHtml(assistant.sector)}
                    </span>
                  </div>

                  <!-- Bottom Caption on Stage -->
                  <div class="xr-companion-stage-caption">
                    <h3 class="xr-companion-name">${escapeHtml(assistant.name)}</h3>
                    <div class="xr-companion-title">${escapeHtml(assistant.title)}</div>
                    <div class="xr-companion-location">
                      <span class="xr-companion-loc-icon">📍</span>
                      <span>${escapeHtml(assistant.environment || curSec)}</span>
                    </div>
                  </div>
                </div>

                <!-- Companion Body & Intelligence Content -->
                <div class="xr-companion-body">
                  <!-- Guiding Methodology Quote -->
                  <blockquote class="xr-companion-quote" style="border-left-color:${assistant.theme};">
                    <p>“${escapeHtml(assistant.quote)}”</p>
                  </blockquote>

                  <!-- Sector Mission / Bio -->
                  <p class="xr-companion-bio">
                    ${escapeHtml(assistant.bio)}
                  </p>

                  <!-- Domain Analytical Focus Chips -->
                  <div class="xr-companion-focus-section">
                    <div class="xr-companion-focus-title">DOMAIN ANALYTICAL FOCUS</div>
                    <div class="xr-companion-chips">
                      ${(assistant.specialties || []).map(sp => `<span class="xr-companion-chip" style="border-color:${assistant.theme}40;background:rgba(33,21,27,0.8);color:var(--xr-text-primary);">${escapeHtml(sp)}</span>`).join('')}
                    </div>
                  </div>

                  <!-- Active Parameter Guidance -->
                  <div class="xr-companion-guidance">
                    <div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.35rem;">
                      <span style="color:${assistant.theme};font-size:0.9rem;">⚡</span>
                      <strong style="font-size:0.8rem;letter-spacing:0.04em;text-transform:uppercase;color:var(--xr-text-primary)">Transparent Feature Scoring</strong>
                    </div>
                    <div style="font-size:0.78rem;color:var(--xr-text-secondary);line-height:1.45;">
                      Adjust the input parameters on the left to evaluate this specific profile. Our regularized linear model calculates exact standardized feature coefficients and risk attributions with holdout cross-validation.
                    </div>
                  </div>
                </div>
              </div>
            </aside>"""

if old_step2_badge in text:
    text = text.replace(old_step2_badge, new_step2_companion, 1)
    print("Updated Step 2 workspace companion panel")
else:
    print("WARNING: old_step2_badge not found")

# 6. Update Step 3: add AI Specialist Risk Verification Card right below hero result card
old_step3_hero = """      <!-- Screen 4 & 7: Hero Result Card -->
      <section class="xr-result-hero-proto">
        <div class="xr-result-hero-left">
          <div class="xr-result-icon-large ${iconClass}">
            ${iconSvg}
          </div>
          <div class="xr-result-meta-box">
            <div class="xr-result-primary-title ${titleClass}">
              ${escapeHtml(risk?.category || (isCls ? primary?.predicted_class : primary?.predicted_value) || "Risk Assessed")}
            </div>
            <div class="xr-result-narrative">
              ${escapeHtml(risk?.mapping_basis || narrativeText)}
            </div>
          </div>
        </div>

        ${heroMetricBoxHtml}
      </section>"""

new_step3_hero = """      <!-- Screen 4 & 7: Hero Result Card -->
      <section class="xr-result-hero-proto">
        <div class="xr-result-hero-left">
          <div class="xr-result-icon-large ${iconClass}">
            ${iconSvg}
          </div>
          <div class="xr-result-meta-box">
            <div class="xr-result-primary-title ${titleClass}">
              ${escapeHtml(risk?.category || (isCls ? primary?.predicted_class : primary?.predicted_value) || "Risk Assessed")}
            </div>
            <div class="xr-result-narrative">
              ${escapeHtml(risk?.mapping_basis || narrativeText)}
            </div>
          </div>
        </div>

        ${heroMetricBoxHtml}
      </section>

      <!-- AI Specialist Risk Verification Card (Phase 5A) -->
      <section class="xr-specialist-assessment-card" style="border-left: 4px solid ${getActiveAssistant(state).theme};">
        <div class="xr-specialist-assessment-inner">
          <div class="xr-specialist-assessment-portrait-wrap" style="border-color:${getActiveAssistant(state).theme};">
            <img
              src="${getActiveAssistant(state).image || `/assets/assistants/${getActiveAssistant(state).id}.jpg`}"
              alt="${escapeHtml(getActiveAssistant(state).name)}"
              class="xr-specialist-assessment-photo"
              onerror="this.style.display='none'; if(this.nextElementSibling) this.nextElementSibling.style.display='flex';"
            />
            <div class="xr-specialist-assessment-fallback" style="display:none;">
              ${getActiveAssistant(state).avatarSvg}
            </div>
            <span class="xr-specialist-assessment-badge" style="background:${getActiveAssistant(state).theme};color:#100A0D;">
              ✓ Verified
            </span>
          </div>
          <div class="xr-specialist-assessment-content">
            <div class="xr-specialist-assessment-header">
              <div>
                <span class="xr-specialist-assessment-name">${escapeHtml(getActiveAssistant(state).name)}</span>
                <span class="xr-specialist-assessment-role">(${escapeHtml(getActiveAssistant(state).title)})</span>
              </div>
              <span class="xr-specialist-assessment-env">📍 ${escapeHtml(getActiveAssistant(state).environment || activeSector)}</span>
            </div>
            <div class="xr-specialist-assessment-text">
              ${escapeHtml(
                riskCategory.includes("HIGH")
                  ? `${getActiveAssistant(state).name} Debrief: High-risk indicators detected for this ${activeSector} profile. Key contributing factors exert heavy upward pressure on risk probability. We recommend inspecting the local feature attribution breakdown in the Explainability Studio before taking clinical or operational actions.`
                  : riskCategory.includes("MODERATE")
                  ? `${getActiveAssistant(state).name} Debrief: Moderate risk variance detected for this ${activeSector} profile. While several features remain nominal, specific risk drivers warrant monitoring. Review feature attributions to examine the primary sensitivities.`
                  : `${getActiveAssistant(state).name} Debrief: Risk metrics remain within nominal baseline safety margins for this ${activeSector} profile. Standardized feature contributions show stable risk dampening across primary indicators.`
              )}
            </div>
          </div>
        </div>
      </section>"""

if old_step3_hero in text:
    text = text.replace(old_step3_hero, new_step3_hero, 1)
    print("Updated Step 3 results stack with specialist assessment card")
else:
    print("WARNING: old_step3_hero not found")

bundle_path.write_text(text, encoding="utf-8")
print("Saved all bundle updates successfully!")
