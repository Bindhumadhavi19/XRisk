from pathlib import Path

css_path = Path(r"C:\Users\bindh\OneDrive\Desktop\project\xrisk\frontend\src\styles\index.css")
css = css_path.read_text(encoding="utf-8")

# 1. Update .xr-form-two-column-wrap
old_2col = """.xr-form-two-column-wrap {
  display: grid;
  grid-template-columns: 1fr 280px;
  gap: 2rem;
  align-items: start;
}

@media (max-width: 960px) {
  .xr-form-two-column-wrap {
    grid-template-columns: 1fr;
  }
}"""

new_2col = """.xr-form-two-column-wrap {
  display: grid;
  grid-template-columns: minmax(0, 1.35fr) minmax(360px, 1fr);
  gap: 2rem;
  align-items: start;
}

@media (max-width: 1080px) {
  .xr-form-two-column-wrap {
    grid-template-columns: 1fr;
    gap: 1.5rem;
  }
}"""

if old_2col in css:
    css = css.replace(old_2col, new_2col, 1)
    print("Updated .xr-form-two-column-wrap grid layout")
else:
    print("WARNING: old_2col not found in index.css")

# 2. Append new Phase 5A styles for Sector Workspace Companion & Specialist Assessment
phase5a_css = """
/* =========================================================================
   PHASE 5A: SECTOR WORKSPACE AI COMPANION & SPECIALIST STAGE
   Charcoal x Crimson Design System + Realistic Human Professional Imaging
   ========================================================================= */

.xr-workspace-companion-panel {
  position: sticky;
  top: 1.5rem;
  display: flex;
  flex-direction: column;
}

.xr-companion-card {
  background: var(--xr-surface, #180F14);
  border: 1px solid var(--xr-border-strong, #48232F);
  border-radius: 14px;
  overflow: hidden;
  box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45);
  display: flex;
  flex-direction: column;
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.xr-companion-card:hover {
  box-shadow: 0 16px 44px rgba(0, 0, 0, 0.6);
}

/* Stage & Photo Container with Authentic Sector Environment */
.xr-companion-stage {
  position: relative;
  width: 100%;
  height: 330px;
  min-height: 330px;
  background: #100A0D;
  overflow: hidden;
}

.xr-companion-photo {
  width: 100%;
  height: 100%;
  object-fit: cover;
  object-position: center 18%;
  display: block;
  transition: transform 0.5s cubic-bezier(0.16, 1, 0.3, 1);
}

.xr-companion-card:hover .xr-companion-photo {
  transform: scale(1.03);
}

.xr-companion-fallback {
  width: 100%;
  height: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #180F14;
}

.xr-companion-stage-scrim {
  position: absolute;
  inset: 0;
  background: linear-gradient(
    180deg,
    rgba(16, 10, 13, 0.4) 0%,
    rgba(16, 10, 13, 0.05) 35%,
    rgba(24, 15, 20, 0.75) 75%,
    rgba(24, 15, 20, 0.98) 100%
  );
  pointer-events: none;
}

/* Floating Top Badges */
.xr-companion-top-badges {
  position: absolute;
  top: 0.85rem;
  left: 0.85rem;
  right: 0.85rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.5rem;
  z-index: 3;
}

.xr-companion-live-status {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  background: rgba(16, 10, 13, 0.8);
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  border: 1px solid rgba(225, 29, 72, 0.35);
  border-radius: 9999px;
  padding: 0.32rem 0.75rem;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.03em;
  color: var(--xr-text-primary, #FFF1F2);
  text-transform: uppercase;
}

.xr-companion-pulse {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
  animation: xr-status-pulse 2s infinite ease-in-out;
}

@keyframes xr-status-pulse {
  0% { transform: scale(0.9); opacity: 0.7; }
  50% { transform: scale(1.25); opacity: 1; }
  100% { transform: scale(0.9); opacity: 0.7; }
}

.xr-companion-sector-badge {
  display: inline-flex;
  align-items: center;
  padding: 0.32rem 0.75rem;
  border-radius: 9999px;
  font-size: 0.74rem;
  font-weight: 700;
  border: 1px solid;
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
}

/* Bottom Caption on Photo Stage */
.xr-companion-stage-caption {
  position: absolute;
  bottom: 0.85rem;
  left: 1.15rem;
  right: 1.15rem;
  z-index: 3;
}

.xr-companion-name {
  font-size: 1.45rem;
  font-weight: 800;
  color: var(--xr-text-primary, #FFF1F2);
  margin: 0 0 0.15rem 0;
  line-height: 1.2;
  letter-spacing: -0.01em;
  text-shadow: 0 2px 10px rgba(0, 0, 0, 0.9);
}

.xr-companion-title {
  font-size: 0.84rem;
  font-weight: 600;
  color: var(--xr-crimson-light, #FB7185);
  margin-bottom: 0.35rem;
  text-shadow: 0 1px 6px rgba(0, 0, 0, 0.8);
}

.xr-companion-location {
  display: flex;
  align-items: center;
  gap: 0.35rem;
  font-size: 0.75rem;
  color: var(--xr-text-secondary, #B9A5AB);
  text-shadow: 0 1px 4px rgba(0, 0, 0, 0.8);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.xr-companion-loc-icon {
  font-size: 0.8rem;
}

/* Companion Card Body Content */
.xr-companion-body {
  padding: 1.15rem 1.25rem 1.35rem 1.25rem;
  background: var(--xr-card, #21151B);
  display: flex;
  flex-direction: column;
  gap: 0.95rem;
}

.xr-companion-quote {
  margin: 0;
  padding: 0.7rem 0.9rem;
  background: rgba(16, 10, 13, 0.55);
  border-left: 3px solid var(--xr-crimson, #E11D48);
  border-radius: 0 8px 8px 0;
  font-size: 0.83rem;
  font-style: italic;
  color: var(--xr-text-primary, #FFF1F2);
  line-height: 1.45;
}

.xr-companion-quote p {
  margin: 0;
}

.xr-companion-bio {
  font-size: 0.8rem;
  color: var(--xr-text-secondary, #B9A5AB);
  line-height: 1.5;
  margin: 0;
}

.xr-companion-focus-section {
  display: flex;
  flex-direction: column;
  gap: 0.45rem;
}

.xr-companion-focus-title {
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: var(--xr-crimson-light, #FB7185);
  text-transform: uppercase;
}

.xr-companion-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
}

.xr-companion-chip {
  font-size: 0.72rem;
  font-weight: 500;
  padding: 0.28rem 0.65rem;
  border-radius: 6px;
  border: 1px solid rgba(72, 35, 47, 0.9);
  background: rgba(16, 10, 13, 0.6);
  color: var(--xr-text-primary, #FFF1F2);
  line-height: 1.2;
}

.xr-companion-guidance {
  background: rgba(16, 10, 13, 0.5);
  border: 1px solid rgba(72, 35, 47, 0.8);
  border-radius: 8px;
  padding: 0.75rem 0.85rem;
}

/* =========================================================================
   SPECIALIST ASSESSMENT CARD IN STEP 3 (RESULTS STACK)
   ========================================================================= */

.xr-specialist-assessment-card {
  background: var(--xr-card, #21151B);
  border: 1px solid var(--xr-border-strong, #48232F);
  border-radius: 12px;
  padding: 1.15rem 1.35rem;
  margin-bottom: 1.25rem;
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.xr-specialist-assessment-card:hover {
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.5);
}

.xr-specialist-assessment-inner {
  display: flex;
  align-items: center;
  gap: 1.15rem;
}

.xr-specialist-assessment-portrait-wrap {
  position: relative;
  width: 68px;
  height: 68px;
  min-width: 68px;
  border-radius: 50%;
  border: 2px solid var(--xr-crimson, #E11D48);
  box-shadow: 0 0 16px rgba(0, 0, 0, 0.4);
}

.xr-specialist-assessment-photo {
  width: 100%;
  height: 100%;
  border-radius: 50%;
  object-fit: cover;
  display: block;
}

.xr-specialist-assessment-fallback {
  width: 100%;
  height: 100%;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #180F14;
}

.xr-specialist-assessment-badge {
  position: absolute;
  bottom: -3px;
  right: -3px;
  font-size: 0.65rem;
  font-weight: 800;
  padding: 0.12rem 0.42rem;
  border-radius: 9999px;
  box-shadow: 0 2px 6px rgba(0, 0, 0, 0.6);
  letter-spacing: 0.02em;
}

.xr-specialist-assessment-content {
  flex: 1;
  min-width: 0;
}

.xr-specialist-assessment-header {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin-bottom: 0.35rem;
}

.xr-specialist-assessment-name {
  font-size: 1.05rem;
  font-weight: 700;
  color: var(--xr-text-primary, #FFF1F2);
}

.xr-specialist-assessment-role {
  font-size: 0.8rem;
  font-weight: 500;
  color: var(--xr-crimson-light, #FB7185);
  margin-left: 0.35rem;
}

.xr-specialist-assessment-env {
  font-size: 0.74rem;
  color: var(--xr-text-secondary, #B9A5AB);
}

.xr-specialist-assessment-text {
  font-size: 0.86rem;
  color: var(--xr-text-primary, #FFF1F2);
  line-height: 1.5;
}

/* =========================================================================
   PHOTOREALISTIC AVATAR SUPPORT IN HUD, MODAL, AND SIDEBAR
   ========================================================================= */

.xr-assistant-photo {
  width: 100%;
  height: 100%;
  border-radius: 50%;
  object-fit: cover;
  display: block;
}

.xr-assistant-photo-thumb {
  width: 100%;
  height: 100%;
  border-radius: 50%;
  object-fit: cover;
  display: block;
}

.xr-roster-avatar-img {
  width: 100%;
  height: 100%;
  border-radius: 50%;
  object-fit: cover;
  display: block;
}

/* Responsive refinements for workspace companion */
@media (max-width: 1080px) {
  .xr-workspace-companion-panel {
    position: static;
    margin-top: 1.5rem;
  }
  .xr-companion-stage {
    height: 280px;
    min-height: 280px;
  }
}

@media (max-width: 640px) {
  .xr-companion-stage {
    height: 240px;
    min-height: 240px;
  }
  .xr-companion-name {
    font-size: 1.25rem;
  }
  .xr-specialist-assessment-inner {
    flex-direction: column;
    align-items: flex-start;
    gap: 0.75rem;
  }
}
"""

css = css + "\n" + phase5a_css
css_path.write_text(css, encoding="utf-8")
print("Saved updated index.css with Phase 5A styles!")
