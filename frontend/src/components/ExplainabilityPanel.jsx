import React, { useState } from "react";
import {
  formatIndianNumber,
  formatInrCurrency,
  isInrMonetaryUnit,
} from "../utils/localeFormatters";
import {
  RISK_TIER_SPECS,
  buildDivergingAttributionData,
  buildHorizontalImportanceData,
  buildRiskGaugeGeometry,
} from "../utils/riskCharts";

export function ExplainabilityPanel({ result, explanation: directExplanation }) {
  const explanation = directExplanation || result?.explanation;
  if (!explanation) {
    return (
      <section className="xr-card">
        <div className="xr-empty-state">
          <h3 style={{ color: "#FFF1F2", marginTop: 0 }}>Explanation Unavailable</h3>
          <p style={{ color: "#B9A5AB", fontSize: "0.9rem" }}>
            The model prediction results did not include an explainability payload.
          </p>
        </div>
      </section>
    );
  }

  const [selectedIdx, setSelectedIdx] = useState(-1);
  const primary = result?.primary_prediction || null;
  const predictions = result?.predictions || [];
  const isCls = result?.task_type === "classification";
  const activeRecord = selectedIdx === -1 ? primary : (predictions[selectedIdx] || primary);
  const risk = activeRecord?.risk_assessment || primary?.risk_assessment;
  const riskCategory = (risk?.category || (isCls ? "LOW RISK" : "NUMERICAL ESTIMATE")).toUpperCase();
  const sector = result?.dataset_source?.sector || "General Risk";

  // Semantic Risk Colors
  let riskColor = "#10B981"; // Emerald
  let pillClass = "xr-risk-no";
  if (riskCategory.includes("HIGH")) {
    riskColor = "#E11D48";
    pillClass = "xr-risk-high";
  } else if (riskCategory.includes("MODERATE")) {
    riskColor = "#F97316";
    pillClass = "xr-risk-moderate";
  } else if (riskCategory.includes("LOW")) {
    riskColor = "#F59E0B";
    pillClass = "xr-risk-low";
  } else if (!isCls && !risk?.is_mapped) {
    riskColor = "#38BDF8";
    pillClass = "xr-risk-neutral";
  }

  // Circular gauge calculations
  const radius = 54;
  const circumference = 2 * Math.PI * radius; // ~339.29
  let dashOffset = circumference;

  let riskPct = null;
  let certaintyPct = null;
  let adverseClass = null;
  let winningClass = activeRecord?.predicted_class != null ? String(activeRecord.predicted_class) : null;

  if (isCls) {
    const probs = activeRecord?.probabilities && typeof activeRecord.probabilities === "object"
      ? activeRecord.probabilities
      : null;
    if (probs) {
      const entries = Object.entries(probs)
        .map(([k, v]) => [String(k), Number(v)])
        .filter(([, v]) => Number.isFinite(v));
      if (entries.length > 0) {
        entries.sort((a, b) => b[1] - a[1]);
        certaintyPct = Number((entries[0][1] * 100).toFixed(1));
        if (!winningClass) winningClass = entries[0][0];
      }
    }

    const backendPosClass = risk?.positive_risk_class || null;
    const metricsPosClass = result?.metrics?.positive_class || result?.model_info?.positive_class || null;
    const explicitBenign = new Set(["0", "no_risk", "no risk", "low_risk", "low risk", "low", "safe", "benign", "healthy", "normal", "retained", "on_time", "no", "false", "negative"]);
    const explicitAdverse = new Set(["1", "high", "high_risk", "high risk", "critical", "severe", "elevated", "alert", "intrusion", "failure", "failure_imminent", "delayed", "churned", "dropout", "readmitted", "default", "fraud", "positive", "yes", "true", "adverse"]);

    if (risk?.risk_percentage !== undefined && risk?.risk_percentage !== null && Number.isFinite(Number(risk.risk_percentage))) {
      riskPct = Number(Number(risk.risk_percentage).toFixed(1));
      adverseClass = backendPosClass || metricsPosClass || null;
    } else if (backendPosClass && probs && probs[backendPosClass] !== undefined) {
      adverseClass = String(backendPosClass);
      riskPct = Number((Number(probs[backendPosClass]) * 100).toFixed(1));
    } else if (risk?.risk_score !== undefined && risk?.risk_score !== null && Number.isFinite(Number(risk.risk_score))) {
      riskPct = Number((Number(risk.risk_score) * 100).toFixed(1));
      adverseClass = backendPosClass || metricsPosClass || null;
    } else if (metricsPosClass && probs && probs[metricsPosClass] !== undefined && risk?.is_mapped !== false) {
      adverseClass = String(metricsPosClass);
      riskPct = Number((Number(probs[metricsPosClass]) * 100).toFixed(1));
    } else if (probs && risk?.is_mapped !== false) {
      const matchedKey = Object.keys(probs).find((k) => {
        const kl = String(k).trim().toLowerCase();
        return !explicitBenign.has(kl) && explicitAdverse.has(kl);
      });
      if (matchedKey && probs[matchedKey] !== undefined) {
        adverseClass = String(matchedKey);
        riskPct = Number((Number(probs[matchedKey]) * 100).toFixed(1));
      }
    }

    const safePct = Math.max(0, Math.min(100, riskPct !== null ? riskPct : (certaintyPct ?? 0)));
    dashOffset = circumference * (1 - safePct / 100);
  } else {
    let tierSweepPct = 50;
    if (riskCategory.includes("HIGH")) tierSweepPct = 85;
    else if (riskCategory.includes("MODERATE")) tierSweepPct = 65;
    else if (riskCategory.includes("LOW")) tierSweepPct = 40;
    else if (riskCategory.includes("NO")) tierSweepPct = 18;
    dashOffset = circumference * (1 - tierSweepPct / 100);
  }

  const predVal = typeof activeRecord?.predicted_value === "number"
    ? activeRecord.predicted_value
    : (activeRecord?.predicted_value != null ? Number(activeRecord.predicted_value) : null);
  const roundedPredVal = predVal !== null && Number.isFinite(predVal) ? Number(predVal.toFixed(4)) : null;
  const predValStr = roundedPredVal !== null ? formatIndianNumber(roundedPredVal, { maxFractionDigits: 4 }) : "N/A";
  const isInr = isInrMonetaryUnit(risk?.units, result?.target_column);

  const importances = explanation.feature_importances || [];
  const maxImp = Math.max(...importances.map((f) => Number(f.importance || 0)), 0.01);

  const factors = activeRecord?.top_factors || [];
  const maxContrib = Math.max(...factors.map((f) => Math.abs(Number(f.contribution) || 0)), 0.05);

  const riskDrivers = factors.filter((f) => Number(f.contribution) > 0).slice(0, 3);
  const mitigators = factors.filter((f) => Number(f.contribution) < 0).slice(0, 3);

  return (
    <div className="xr-explain-container">
      {/* 1. PREDICTION OVERVIEW CARD WITH 4-TIER SEMANTIC RISK GAUGE */}
      <section className="xr-overview-hero-card">
        {(() => {
          const fillFraction = isCls
            ? riskPct !== null
              ? riskPct / 100
              : certaintyPct !== null
              ? certaintyPct / 100
              : null
            : null;
          const geom = buildRiskGaugeGeometry({ riskAssessment: risk, fillFraction });
          const valueLabel = isCls
            ? riskPct !== null
              ? `${riskPct.toFixed(1)}%`
              : certaintyPct !== null
              ? `${certaintyPct.toFixed(1)}%`
              : "N/A"
            : isInr
            ? formatInrCurrency(predVal)
            : predValStr;
          const subLabel = isCls
            ? riskPct !== null
              ? "Risk Probability"
              : "Top Class Share"
            : isInr
            ? "Indian Rupee (INR)"
            : risk?.units || "Continuous Output";
          const valFill = geom.isMapped ? geom.spec.brightHex : "#38BDF8";

          return (
            <div className="xr-semi-gauge-card dark">
              <svg
                className="xr-semi-gauge-svg"
                viewBox="0 0 240 144"
                role="img"
                aria-label={`Risk assessment gauge for ${riskCategory}`}
              >
                <title>{`Risk assessment gauge for ${riskCategory}`}</title>
                <path
                  d="M 36.00 114.00 A 84 84 0 0 1 204.00 114.00"
                  fill="none"
                  stroke="rgba(255, 241, 242, 0.07)"
                  strokeWidth="18"
                  strokeLinecap="round"
                />
                {geom.zones.map((z) => (
                  <path
                    key={z.code}
                    d={z.path}
                    fill="none"
                    stroke={z.hex}
                    strokeWidth={z.isActive ? 14 : 10}
                    strokeOpacity={z.isActive ? 1 : geom.isMapped ? 0.35 : 0.22}
                  >
                    <title>{`${z.icon} ${z.label}`}</title>
                  </path>
                ))}
                {geom.activeArcPath && (
                  <path
                    d={geom.activeArcPath}
                    fill="none"
                    stroke={valFill}
                    strokeWidth="3.5"
                    strokeOpacity="0.7"
                    strokeLinecap="round"
                  />
                )}
                {geom.needle && (
                  <>
                    <polygon points={geom.needle.polygon} fill={valFill} stroke="#100A0D" strokeWidth="1.2" />
                    <circle cx={geom.needle.dotX} cy={geom.needle.dotY} r="4.5" fill="#FFF1F2" stroke={valFill} strokeWidth="2" />
                  </>
                )}
                <text
                  x={geom.cx}
                  y={geom.cy - 22}
                  textAnchor="middle"
                  fontSize={String(valueLabel).length <= 7 ? "21" : String(valueLabel).length <= 12 ? "16" : "13"}
                  fontWeight="900"
                  fill={valFill}
                >
                  {valueLabel}
                </text>
                <text x={geom.cx} y={geom.cy - 4} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#B9A5AB">
                  {subLabel}
                </text>
                <text x="26" y="133" textAnchor="start" fontSize="9" fontWeight="700" fill={RISK_TIER_SPECS[0].hex}>
                  ✓ NO RISK
                </text>
                <text x="214" y="133" textAnchor="end" fontSize="9" fontWeight="700" fill={RISK_TIER_SPECS[3].hex}>
                  ◆ HIGH RISK
                </text>
              </svg>
              <div className="xr-semi-gauge-legend" aria-label="4-level risk color legend">
                {RISK_TIER_SPECS.map((t) => (
                  <span
                    key={t.code}
                    className={`xr-gauge-legend-item ${geom.isMapped && t.code === geom.spec.code ? "active" : ""}`}
                    style={{ color: "#B9A5AB" }}
                  >
                    <span className="xr-gauge-legend-swatch" style={{ background: t.hex }} />
                    <span>{t.icon} {t.shortLabel}</span>
                  </span>
                ))}
              </div>
            </div>
          );
        })()}

        <div className="xr-overview-meta-col">
          <div className="xr-overview-top-row">
            <span className="xr-sector-tag">{sector}</span>
            <span className={`xr-risk-pill ${pillClass}`}>{riskCategory}</span>
            {result?.task_type && (
              <span className="xr-badge xr-badge-accent">
                Task: {String(result.task_type).toUpperCase()}
              </span>
            )}
            {result?.model?.name && (
              <span className="xr-badge">
                Model: {String(result.model.name).replace(/_/g, " ")}
              </span>
            )}
          </div>

          <h2 className="xr-overview-primary-title" style={{ color: riskColor }}>
            {riskCategory}: Target <code>{result?.target_column || "target"}</code>
          </h2>

          <p className="xr-overview-narrative">
            {risk?.mapping_basis || "Prediction computed by the verified XRisk machine learning pipeline."}
          </p>

          <div className="xr-overview-kpi-grid">
            {isCls ? (
              <>
                <div className="xr-overview-kpi-box">
                  <span className="xr-overview-kpi-label">Model Risk Probability</span>
                  <div className="xr-overview-kpi-value" style={{ color: riskColor }}>
                    {riskPct !== null ? `${riskPct.toFixed(1)}%` : "N/A"}
                  </div>
                  <span className="xr-overview-kpi-sub">
                    {adverseClass ? `Adverse class (${adverseClass})` : "Adverse class posterior"}
                  </span>
                </div>
                <div className="xr-overview-kpi-box">
                  <span className="xr-overview-kpi-label">Prediction Certainty</span>
                  <div className="xr-overview-kpi-value" style={{ color: "#FFF1F2" }}>
                    {certaintyPct !== null ? `${certaintyPct.toFixed(1)}%` : "N/A"}
                  </div>
                  <span className="xr-overview-kpi-sub">
                    {winningClass ? `Winning class (${winningClass})` : "Winning class confidence"}
                  </span>
                </div>
                <div className="xr-overview-kpi-box">
                  <span className="xr-overview-kpi-label">Threshold Tier</span>
                  <div className="xr-overview-kpi-value">{riskCategory}</div>
                  <span className="xr-overview-kpi-sub">Domain risk classification</span>
                </div>
              </>
            ) : (
              <>
                <div className="xr-overview-kpi-box">
                  <span className="xr-overview-kpi-label">Predicted Numerical Value</span>
                  <div className="xr-overview-kpi-value" style={{ color: riskColor }}>
                    {isInr ? formatInrCurrency(predVal) : `${predValStr}${risk?.units ? ` ${risk.units}` : ""}`}
                  </div>
                  <span className="xr-overview-kpi-sub">Point regression estimate</span>
                </div>
                <div className="xr-overview-kpi-box">
                  <span className="xr-overview-kpi-label">Holdout Test MAE</span>
                  <div className="xr-overview-kpi-value" style={{ color: "#FFF1F2" }}>
                    ±{result?.metrics?.mae !== undefined
                      ? (isInr
                          ? formatInrCurrency(Number(result.metrics.mae))
                          : formatIndianNumber(Number(Number(result.metrics.mae).toFixed(2)), { minFractionDigits: 2, maxFractionDigits: 2 }))
                      : "N/A"}
                  </div>
                  <span className="xr-overview-kpi-sub">Mean absolute deviation</span>
                </div>
                <div className="xr-overview-kpi-box">
                  <span className="xr-overview-kpi-label">Holdout R² Variance</span>
                  <div className="xr-overview-kpi-value" style={{ color: "#38BDF8" }}>
                    {result?.metrics?.r2 !== undefined ? Number(result.metrics.r2).toFixed(4) : "N/A"}
                  </div>
                  <span className="xr-overview-kpi-sub">Goodness-of-fit indicator</span>
                </div>
              </>
            )}
          </div>
        </div>
      </section>

      {/* 2 & 3. TWO-COLUMN GRID: GLOBAL IMPORTANCE & LOCAL DIVERGING ATTRIBUTION */}
      <section className="xr-explain-proto-grid">
        {/* GLOBAL FEATURE IMPORTANCE */}
        <div className="xr-feature-card">
          <div className="xr-feature-card-title">
            <span>
              {explanation.method === "tree_feature_importance"
                ? "Global Feature Importance (Tree Ensemble Impurity)"
                : "Global Feature Importance (Standardized Coefficients)"}
            </span>
            <span style={{ fontSize: "0.75rem", fontWeight: 600, color: "#B9A5AB" }}>Ranked</span>
          </div>
          <div className="xr-feature-card-subtitle">
            {explanation.method === "tree_feature_importance"
              ? "Aggregated split impurity reduction across active features (non-directional magnitude only)."
              : "Normalized |β_j| across active tabular features. Direction indicates whether higher values drive or mitigate model-assessed risk."}
          </div>
          {(() => {
            const chartData = buildHorizontalImportanceData(importances, {
              mode: explanation.method === "tree_feature_importance" ? "tree_impurity" : "coefficients",
              maxItems: 8,
            });
            if (!chartData.rows.length) return null;
            const labelW = 165;
            const plotW = 299;
            const rowH = 30;
            const h = 44 + chartData.rows.length * rowH;
            return (
              <div className="xr-svg-chart-shell">
                <svg className="xr-svg-chart" viewBox={`0 0 540 ${h}`} role="img" aria-label="Global Feature Importance Horizontal Bar Chart">
                  {chartData.rows.map((r, idx) => {
                    const y = 22 + idx * rowH;
                    const barW = Math.max(4, r.ratio * plotW);
                    return (
                      <g key={r.feature}>
                        <title>{`#${r.rank} ${r.feature}: ${r.pctText}`}</title>
                        <text x={labelW - 8} y={y + 17} textAnchor="end" fontSize="11" fontWeight="700" fill="#FFF1F2">
                          #{r.rank} {r.feature.length > 20 ? `${r.feature.slice(0, 18)}…` : r.feature}
                        </text>
                        <rect x={labelW} y={y + 5} width={plotW} height="16" rx="4" fill="#100A0D" stroke="#3B1D28" strokeWidth="1" />
                        <rect x={labelW} y={y + 5} width={barW.toFixed(1)} height="16" rx="4" fill={r.color} fillOpacity="0.9" />
                        <text x={labelW + plotW + 8} y={y + 17} fontSize="10.5" fontWeight="800" fill="#FFF1F2">
                          {r.icon} {r.pctText}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>
            );
          })()}
          <div>
            {importances.slice(0, 8).map((item, idx) => {
              const imp = Number(item.importance || 0);
              const pctVal = (imp * 100).toFixed(1);
              const barWidth = Math.max(6, Math.min(100, (imp / maxImp) * 100));
              const isTreeImp = explanation.method === "tree_feature_importance" || item.direction === "non_directional";
              const isInc = item.direction === "positive" || item.direction === "increases_risk" || Number(item.signed_weight) > 0;
              const weightStr = item.signed_weight != null
                ? `${item.signed_weight >= 0 ? "+" : ""}${Number(item.signed_weight).toFixed(3)}`
                : "";

              return (
                <div key={item.feature} className="xr-ranked-feature-row" title={item.plain_english || item.feature}>
                  <div className="xr-ranked-feature-top">
                    <div style={{ display: "flex", alignItems: "center" }}>
                      <span className="xr-ranked-rank-badge">#{idx + 1}</span>
                      <span className="xr-ranked-name">{item.feature}</span>
                    </div>
                    <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                      {isTreeImp ? (
                        <span className="xr-ranked-badge-imp">◆ Non-Directional Impurity</span>
                      ) : isInc ? (
                        <span className="xr-ranked-badge-inc">▲ Increases Risk</span>
                      ) : (
                        <span className="xr-ranked-badge-dec">▼ Mitigates Risk</span>
                      )}
                      <strong style={{ color: "#FFF1F2", fontSize: "0.84rem" }}>{pctVal}%</strong>
                    </div>
                  </div>
                  <div className="xr-ranked-bar-track">
                    <div
                      className={
                        isTreeImp
                          ? "xr-ranked-bar-fill-imp"
                          : isInc
                          ? "xr-ranked-bar-fill-inc"
                          : "xr-ranked-bar-fill-dec"
                      }
                      style={{ width: `${barWidth}%` }}
                    />
                  </div>
                  <div className="xr-ranked-feature-meta">
                    <span>
                      {isTreeImp ? (
                        <>Impurity weight: <code>{pctVal}%</code> (magnitude-only)</>
                      ) : (
                        <>Standardized weight: <code>β = {weightStr}</code></>
                      )}
                    </span>
                    <span style={{ fontSize: "0.72rem", color: "#B9A5AB" }}>{item.plain_english}</span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* LOCAL FEATURE ATTRIBUTION (ZERO-CENTERED DIVERGING) */}
        <div className="xr-feature-card">
          <div className="xr-feature-card-title">
            <span>Instance-Level Diverging Feature Attribution</span>
            <span style={{ fontSize: "0.75rem", fontWeight: 600, color: "#B9A5AB" }}>Zero-Centered</span>
          </div>
          <div className="xr-feature-card-subtitle">
            Directional contribution of individual input values towards higher risk (Crimson) versus lower risk (Cyan).
          </div>

          <div style={{ marginBottom: "1rem", paddingBottom: "0.85rem", borderBottom: "1px solid rgba(72,35,47,0.8)" }}>
            <label htmlFor="xr-instance-select-react" style={{ fontSize: "0.78rem", fontWeight: 700, color: "#FFF1F2", display: "block", marginBottom: "0.35rem" }}>
              Select Prediction Instance to Explain:
            </label>
            <select
              id="xr-instance-select-react"
              className="xr-select"
              style={{ width: "100%", fontSize: "0.82rem" }}
              value={selectedIdx}
              onChange={(e) => setSelectedIdx(Number(e.target.value))}
            >
              {primary && (
                <option value="-1">
                  ★ Step 2 Input Record — Pred: {isCls ? primary.predicted_class : primary.predicted_value} ({primary.risk_assessment?.category || ""})
                </option>
              )}
              {predictions.map((p, idx) => (
                <option key={p.row_index ?? idx} value={idx}>
                  Holdout Row #{p.row_index} — Pred: {isCls ? p.predicted_class : p.predicted_value} (Actual: {isCls ? p.actual_class : p.actual_value})
                </option>
              ))}
            </select>
          </div>

          <div className="xr-diverging-chart-wrap">
            {(() => {
              const divData = buildDivergingAttributionData(factors, { maxItems: 6, decimals: 3 });
              if (!divData.rows.length) return null;
              const labelW = 158;
              const trackW = 314;
              const zeroX = labelW + trackW / 2;
              const halfW = trackW / 2;
              const rowH = 30;
              const h = 50 + divData.rows.length * rowH;
              return (
                <div className="xr-svg-chart-shell">
                  <svg className="xr-svg-chart" viewBox={`0 0 560 ${h}`} role="img" aria-label="Local Feature Contribution Chart">
                    <line x1={zeroX} y1={22} x2={zeroX} y2={h - 24} stroke="#FFF1F2" strokeOpacity="0.55" strokeDasharray="3 3" />
                    {divData.rows.map((r, idx) => {
                      const y = 26 + idx * rowH;
                      const barLen = Math.max(r.contribution === 0 ? 0 : 4, r.ratio * (halfW - 4));
                      const barX = r.isNeg ? zeroX - barLen : zeroX;
                      return (
                        <g key={r.feature}>
                          <title>{`${r.feature}: ${r.formattedVal}`}</title>
                          <text x={labelW - 8} y={y + 18} textAnchor="end" fontSize="10.5" fontWeight="700" fill="#FFF1F2">
                            {r.feature.length > 21 ? `${r.feature.slice(0, 19)}…` : r.feature}
                          </text>
                          <rect x={labelW} y={y + 5} width={trackW} height="16" rx="4" fill="#100A0D" stroke="#3B1D28" strokeWidth="1" />
                          {barLen > 0 && <rect x={barX.toFixed(1)} y={y + 5} width={barLen.toFixed(1)} height="16" rx="3" fill={r.color} />}
                          <text x={labelW + trackW + 8} y={y + 18} fontSize="10" fontFamily="monospace" fontWeight="800" fill={r.color}>
                            {r.icon} {r.formattedVal}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                </div>
              );
            })()}
            <div className="xr-diverging-legend-row">
              <span className="xr-diverging-legend-neg">← Mitigating Factors (Reduces Risk)</span>
              <span className="xr-diverging-legend-zero">[ 0.0 Center Baseline ]</span>
              <span className="xr-diverging-legend-pos">Risk Drivers (Increases Risk) →</span>
            </div>
            {factors.slice(0, 6).map((f) => {
              const c = Number(f.contribution || 0);
              const isPos = c > 0;
              const isNeg = c < 0;
              const widthPct = Math.max(4, Math.min(46, (Math.abs(c) / maxContrib) * 46));
              const valStr = activeRecord?.input_features?.[f.feature] !== undefined
                ? `Value: ${activeRecord.input_features[f.feature]}`
                : "";

              return (
                <div key={f.feature} className="xr-diverging-row" title={f.plain_english || `${f.feature}: ${c}`}>
                  <div className="xr-diverging-header">
                    <span className="xr-diverging-title">{f.feature}</span>
                    {valStr && <span className="xr-diverging-input-val">{valStr}</span>}
                  </div>
                  <div className="xr-diverging-axis-track" role="img" aria-label={`${f.feature} contribution ${c.toFixed(3)}`}>
                    <div className="xr-diverging-center-line" />
                    <div className="xr-diverging-zero-marker">0.0</div>
                    {isNeg ? (
                      <>
                        <div className="xr-diverging-bar-neg" style={{ width: `${widthPct}%` }} />
                        <span className="xr-diverging-val-text left">{c.toFixed(3)}</span>
                      </>
                    ) : isPos ? (
                      <>
                        <div className="xr-diverging-bar-pos" style={{ width: `${widthPct}%` }} />
                        <span className="xr-diverging-val-text right">+{c.toFixed(3)}</span>
                      </>
                    ) : (
                      <span className="xr-diverging-val-text right" style={{ color: "#B9A5AB" }}>0.000</span>
                    )}
                  </div>
                  <div className="xr-diverging-desc">
                    {f.plain_english || (isPos ? "Pushes prediction toward higher risk" : "Pushes prediction toward lower risk")}
                  </div>
                </div>
              );
            })}
          </div>

          <div className="xr-baseline-note-box">
            <strong>Baseline / Intercept Note:</strong> Standardized linear regression and logistic log-odds models calculate individual prediction contributions (z_j · β_j) centered at zero (sample mean μ_j = 0). Factors are shown as zero-centered diverging forces; they represent independent linear additive contributions rather than sequential waterfall steps.
          </div>
        </div>
      </section>

      {/* 4. EXPLANATION SUMMARY & GOVERNANCE */}
      <section className="xr-card" style={{ marginTop: "1.5rem" }}>
        <div className="xr-card-header">
          <div>
            <h2 className="xr-card-title">Executive Explanation Summary &amp; Methodological Governance</h2>
            <p className="xr-card-desc">
              Algorithmic interpretation of model predictions, key directional drivers, and strict scientific safeguards.
            </p>
          </div>
        </div>

        <div style={{ fontSize: "0.92rem", color: "#FFF1F2", lineHeight: 1.55, background: "#2B1921", border: "1px solid #48232F", borderRadius: "6px", padding: "1rem 1.25rem", marginBottom: "1.25rem" }}>
          <strong>Prediction Synthesis:</strong> {explanation.plain_language_summary || "The prediction is explained by linear standardized feature associations."}
        </div>

        <div className="xr-summary-driver-grid">
          <div className="xr-driver-box pos">
            <div className="xr-driver-header pos">
              <span>▲ Primary Risk Drivers (Higher Exposure)</span>
            </div>
            {riskDrivers.length > 0 ? (
              riskDrivers.map((d) => (
                <div key={d.feature} className="xr-driver-item">
                  <strong>{d.feature}</strong> (+{Number(d.contribution).toFixed(3)}):{" "}
                  <span style={{ color: "#B9A5AB" }}>{d.plain_english || "Increases predicted risk."}</span>
                </div>
              ))
            ) : (
              <div style={{ fontSize: "0.82rem", color: "#B9A5AB" }}>No major positive risk drivers detected for this record.</div>
            )}
          </div>

          <div className="xr-driver-box neg">
            <div className="xr-driver-header neg">
              <span>▼ Primary Mitigating Factors (Protective)</span>
            </div>
            {mitigators.length > 0 ? (
              mitigators.map((d) => (
                <div key={d.feature} className="xr-driver-item">
                  <strong>{d.feature}</strong> ({Number(d.contribution).toFixed(3)}):{" "}
                  <span style={{ color: "#B9A5AB" }}>{d.plain_english || "Reduces predicted risk."}</span>
                </div>
              ))
            ) : (
              <div style={{ fontSize: "0.82rem", color: "#B9A5AB" }}>No major protective/mitigating factors detected for this record.</div>
            )}
          </div>
        </div>

        <div className="xr-explain-callout-info">
          <span style={{ fontWeight: 900, fontSize: "1.15rem", color: "#FB7185" }}>⚠</span>
          <div>
            <strong style={{ color: "#FFF1F2" }}>Important Methodological Disclaimer (Association vs. Causation):</strong>
            <div style={{ color: "#B9A5AB", marginTop: "0.25rem" }}>
              {explanation.causal_disclaimer || "Feature importances reflect statistical associations within the fitted model and do not establish clinical or financial causation."}
            </div>
          </div>
        </div>

        {explanation.limitations && explanation.limitations.length > 0 && (
          <div style={{ background: "#180F14", border: "1px solid #48232F", borderRadius: "6px", padding: "1rem 1.25rem" }}>
            <span style={{ fontSize: "0.8rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "#FFF1F2", display: "block", marginBottom: "0.4rem" }}>
              Model Framework Assumptions &amp; Scientific Limitations
            </span>
            <ul className="xr-limitations-list-clean">
              {explanation.limitations.map((lim, idx) => (
                <li key={idx}>{lim}</li>
              ))}
            </ul>
          </div>
        )}
      </section>
    </div>
  );
}
