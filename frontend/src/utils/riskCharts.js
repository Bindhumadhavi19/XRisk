/**
 * Shared graphical risk & explainability chart builders for XRisk.
 *
 * Uses zero external chart dependencies and strictly consumes real model outputs
 * returned by the backend without modifying thresholds or fabricating missing data.
 * Implements XRisk's 4-level accessible risk system (Green, Yellow, Orange, Red)
 * paired with distinct geometric icons and ARIA labels.
 */

export const RISK_TIER_SPECS = [
  {
    code: "NO_RISK",
    spacedKey: "NO RISK",
    label: "NO RISK",
    shortLabel: "No",
    icon: "✓",
    pillClass: "xr-risk-no",
    hex: "#16A34A",
    brightHex: "#22C55E",
    textHex: "#4ADE80",
    bgHex: "rgba(22, 163, 74, 0.16)",
    range: [0.0, 0.20],
    midpoint: 0.10,
  },
  {
    code: "LOW_RISK",
    spacedKey: "LOW RISK",
    label: "LOW RISK",
    shortLabel: "Low",
    icon: "◐",
    pillClass: "xr-risk-low",
    hex: "#EAB308",
    brightHex: "#FACC15",
    textHex: "#FDE047",
    bgHex: "rgba(234, 179, 8, 0.18)",
    range: [0.20, 0.45],
    midpoint: 0.325,
  },
  {
    code: "MODERATE_RISK",
    spacedKey: "MODERATE RISK",
    label: "MODERATE RISK",
    shortLabel: "Mod",
    icon: "▲",
    pillClass: "xr-risk-moderate",
    hex: "#F97316",
    brightHex: "#FB923C",
    textHex: "#FDBA74",
    bgHex: "rgba(249, 115, 22, 0.18)",
    range: [0.45, 0.70],
    midpoint: 0.575,
  },
  {
    code: "HIGH_RISK",
    spacedKey: "HIGH RISK",
    label: "HIGH RISK",
    shortLabel: "High",
    icon: "◆",
    pillClass: "xr-risk-high",
    hex: "#DC2626",
    brightHex: "#EF4444",
    textHex: "#FCA5A5",
    bgHex: "rgba(220, 38, 38, 0.20)",
    range: [0.70, 1.0],
    midpoint: 0.85,
  },
];

export const UNMAPPED_TIER_SPEC = {
  code: "UNMAPPED",
  spacedKey: "UNMAPPED",
  label: "UNMAPPED",
  shortLabel: "Scalar",
  icon: "●",
  pillClass: "xr-risk-unmapped",
  hex: "#38BDF8",
  brightHex: "#7DD3FC",
  textHex: "#7DD3FC",
  bgHex: "rgba(56, 189, 248, 0.16)",
  midpoint: 0.5,
};

export function escapeChartText(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function resolveRiskTierSpec(riskAssessment, fallbackCategory = "") {
  const code = String(riskAssessment?.code || "").toUpperCase().trim();
  const cat = String(riskAssessment?.category || fallbackCategory || "")
    .toUpperCase()
    .trim();

  if (code === "NO_RISK" || cat === "NO RISK") return RISK_TIER_SPECS[0];
  if (code === "LOW_RISK" || cat === "LOW RISK") return RISK_TIER_SPECS[1];
  if (code === "MODERATE_RISK" || cat === "MODERATE RISK") return RISK_TIER_SPECS[2];
  if (code === "HIGH_RISK" || cat === "HIGH RISK") return RISK_TIER_SPECS[3];
  if (riskAssessment?.is_mapped === false || code === "UNMAPPED") {
    return UNMAPPED_TIER_SPEC;
  }
  if (cat.includes("HIGH")) return RISK_TIER_SPECS[3];
  if (cat.includes("MODERATE")) return RISK_TIER_SPECS[2];
  if (cat.includes("LOW")) return RISK_TIER_SPECS[1];
  if (cat.includes("NO")) return RISK_TIER_SPECS[0];
  return UNMAPPED_TIER_SPEC;
}

function polarToCartesian(cx, cy, r, angleDeg) {
  const rad = (angleDeg * Math.PI) / 180;
  return {
    x: cx + r * Math.cos(rad),
    y: cy + r * Math.sin(rad),
  };
}

function describeArc(cx, cy, r, startDeg, endDeg) {
  const start = polarToCartesian(cx, cy, r, startDeg);
  const end = polarToCartesian(cx, cy, r, endDeg);
  const largeArc = Math.abs(endDeg - startDeg) > 180 ? 1 : 0;
  return `M ${start.x.toFixed(2)} ${start.y.toFixed(2)} A ${r} ${r} 0 ${largeArc} 1 ${end.x.toFixed(2)} ${end.y.toFixed(2)}`;
}

/**
 * Compute deterministic semicircular risk gauge geometry.
 * Angles go from 180deg (left, 0%) through 270deg (top, 50%) to 360deg (right, 100%).
 */
export function buildRiskGaugeGeometry({
  riskAssessment,
  fillFraction = null,
}) {
  const spec = resolveRiskTierSpec(riskAssessment);
  const isMapped = riskAssessment?.is_mapped !== false && spec.code !== "UNMAPPED";
  const clampedFrac =
    fillFraction !== null && Number.isFinite(Number(fillFraction))
      ? Math.max(0, Math.min(1, Number(fillFraction)))
      : isMapped
      ? spec.midpoint
      : null;

  const cx = 120;
  const cy = 114;
  const radius = 84;
  const gap = 2.5;

  const zones = RISK_TIER_SPECS.map((tier, idx) => {
    const startDeg = 180 + tier.range[0] * 180 + (idx === 0 ? 0 : gap / 2);
    const endDeg = 180 + tier.range[1] * 180 - (idx === 3 ? 0 : gap / 2);
    return {
      ...tier,
      isActive: isMapped && tier.code === spec.code,
      path: describeArc(cx, cy, radius, startDeg, endDeg),
    };
  });

  let needle = null;
  let activeArcPath = "";
  if (clampedFrac !== null) {
    const targetDeg = 180 + clampedFrac * 180;
    const tip = polarToCartesian(cx, cy, radius - 20, targetDeg);
    const baseLeft = polarToCartesian(cx, cy, radius + 6, targetDeg - 4.5);
    const baseRight = polarToCartesian(cx, cy, radius + 6, targetDeg + 4.5);
    const dotPos = polarToCartesian(cx, cy, radius, targetDeg);
    needle = {
      tipX: tip.x,
      tipY: tip.y,
      dotX: dotPos.x,
      dotY: dotPos.y,
      polygon: `${baseLeft.x.toFixed(2)},${baseLeft.y.toFixed(2)} ${tip.x.toFixed(2)},${tip.y.toFixed(2)} ${baseRight.x.toFixed(2)},${baseRight.y.toFixed(2)}`,
      angleDeg: targetDeg,
    };
    if (clampedFrac > 0.01) {
      activeArcPath = describeArc(cx, cy, radius - 14, 180, targetDeg);
    }
  }

  return {
    spec,
    isMapped,
    clampedFrac,
    cx,
    cy,
    radius,
    zones,
    needle,
    activeArcPath,
  };
}

export function renderSemiCircularRiskGaugeHtml({
  riskAssessment,
  valueLabel = "N/A",
  subLabel = "",
  fillFraction = null,
  ariaLabel = "",
  lightBg = false,
  svgClass = "xr-semi-gauge-svg",
}) {
  const geom = buildRiskGaugeGeometry({ riskAssessment, fillFraction });
  const { spec, isMapped, cx, cy, zones, needle, activeArcPath } = geom;
  const titleText = ariaLabel || `Risk gauge: ${spec.label} (${valueLabel})`;
  const valueFill = isMapped ? (lightBg ? spec.hex : spec.brightHex) : (lightBg ? "#0369a1" : "#38BDF8");
  const subFill = lightBg ? "#475569" : "#B9A5AB";
  const trackBgStroke = lightBg ? "rgba(15, 23, 42, 0.08)" : "rgba(255, 241, 242, 0.07)";
  const legendColor = lightBg ? "#334155" : "#B9A5AB";

  const valStr = String(valueLabel ?? "N/A");
  const valFontSize = valStr.length <= 7 ? 21 : valStr.length <= 12 ? 16 : 13;

  return `
    <div class="xr-semi-gauge-card ${lightBg ? "light" : "dark"}">
      <svg
        class="${escapeChartText(svgClass)}"
        viewBox="0 0 240 144"
        role="img"
        aria-label="${escapeChartText(titleText)}"
      >
        <title>${escapeChartText(titleText)}</title>
        <path
          d="${describeArc(cx, cy, 84, 180, 360)}"
          fill="none"
          stroke="${trackBgStroke}"
          stroke-width="18"
          stroke-linecap="round"
        />
        ${zones
          .map(
            (z) => `
          <path
            d="${z.path}"
            fill="none"
            stroke="${z.hex}"
            stroke-width="${z.isActive ? 14 : 10}"
            stroke-opacity="${z.isActive ? "1" : isMapped ? "0.35" : "0.22"}"
            stroke-linecap="butt"
          >
            <title>${escapeChartText(z.icon + " " + z.label)}</title>
          </path>
        `
          )
          .join("")}
        ${
          activeArcPath
            ? `<path d="${activeArcPath}" fill="none" stroke="${valueFill}" stroke-width="3.5" stroke-opacity="0.7" stroke-linecap="round" />`
            : ""
        }
        ${
          needle
            ? `
          <polygon points="${needle.polygon}" fill="${valueFill}" stroke="${lightBg ? "#FFFFFF" : "#100A0D"}" stroke-width="1.2" />
          <circle cx="${needle.dotX.toFixed(2)}" cy="${needle.dotY.toFixed(2)}" r="4.5" fill="${lightBg ? "#FFFFFF" : "#FFF1F2"}" stroke="${valueFill}" stroke-width="2" />
        `
            : ""
        }
        <text x="${cx}" y="${cy - 22}" text-anchor="middle" font-size="${valFontSize}" font-weight="900" fill="${valueFill}">
          ${escapeChartText(valStr)}
        </text>
        <text x="${cx}" y="${cy - 4}" text-anchor="middle" font-size="9.5" font-weight="700" fill="${subFill}">
          ${escapeChartText(subLabel)}
        </text>
        <text x="24" y="133" text-anchor="start" font-size="9" font-weight="700" fill="${RISK_TIER_SPECS[0].hex}">✓ NO RISK</text>
        <text x="216" y="133" text-anchor="end" font-size="9" font-weight="700" fill="${RISK_TIER_SPECS[3].hex}">◆ HIGH RISK</text>
      </svg>
      <div class="xr-semi-gauge-legend" aria-label="4-level risk color legend">
        ${RISK_TIER_SPECS.map(
          (t) => `
          <span class="xr-gauge-legend-item ${isMapped && t.code === spec.code ? "active" : ""}" style="color:${legendColor}">
            <span class="xr-gauge-legend-swatch" style="background:${t.hex}"></span>
            <span>${t.icon} ${t.shortLabel}</span>
          </span>
        `
        ).join("")}
      </div>
    </div>
  `;
}

export function buildStackedDistributionData(dist) {
  if (!dist || typeof dist !== "object") return null;
  const getCount = (spacedKey, slugKey) => Number(dist[spacedKey] ?? dist[slugKey] ?? 0);

  const segments = RISK_TIER_SPECS.map((t) => ({
    ...t,
    count: getCount(t.spacedKey, t.slugKey),
  }));
  const unmappedCount = getCount("UNMAPPED", "UNMAPPED");
  const mappedTotal = segments.reduce((sum, s) => sum + s.count, 0);
  const total = mappedTotal + unmappedCount;

  if (mappedTotal === 0 && unmappedCount === 0) return null;

  const allSegments =
    unmappedCount > 0
      ? [...segments, { ...UNMAPPED_TIER_SPEC, count: unmappedCount }]
      : segments;

  return {
    total: Math.max(1, total),
    mappedTotal,
    unmappedCount,
    segments: allSegments.map((seg) => ({
      ...seg,
      pct: ((seg.count / Math.max(1, total)) * 100).toFixed(1),
    })),
  };
}

export function renderStackedRiskDistributionBarHtml(dist) {
  const data = buildStackedDistributionData(dist);
  if (!data || data.mappedTotal === 0) return "";

  const nonZeroSegments = data.segments.filter((s) => s.count > 0);
  const segHtml = nonZeroSegments
    .map(
      (s) => `
      <div
        class="xr-dist-stacked-seg"
        style="width:${s.pct}%;background:${s.hex}"
        role="img"
        aria-label="${escapeChartText(`${s.label}: ${s.count} records (${s.pct}%)`)}"
        title="${escapeChartText(`${s.icon} ${s.label}: ${s.count} of ${data.total} records (${s.pct}%)`)}"
      >
        ${Number(s.pct) >= 12 ? `<span>${s.icon} ${s.pct}%</span>` : ""}
      </div>
    `
    )
    .join("");

  const legendHtml = data.segments
    .map(
      (s) => `
      <span class="xr-dist-legend-chip">
        <span class="xr-gauge-legend-swatch" style="background:${s.hex}"></span>
        <span>${s.icon} ${escapeChartText(s.label)}: <strong style="color:#FFF1F2">${s.count}</strong> (${s.pct}%)</span>
      </span>
    `
    )
    .join("");

  return `
    <div class="xr-dist-stacked-wrap" aria-label="Semantic risk distribution stacked bar">
      <div class="xr-dist-stacked-track">${segHtml}</div>
      <div class="xr-dist-legend-row">${legendHtml}</div>
    </div>
  `;
}

/**
 * Pure geometry builder for Horizontal Feature Importance SVG Bar Chart.
 */
export function buildHorizontalImportanceData(items = [], { mode = "coefficients", maxItems = 8 } = {}) {
  const slice = (items || []).slice(0, maxItems);
  const maxImp = Math.max(...slice.map((f) => Number(f.importance || 0)), 0.0001);

  return {
    maxImp,
    rows: slice.map((item, idx) => {
      const imp = Math.max(0, Number(item.importance || 0));
      const pctVal = (imp * 100).toFixed(1);
      const ratio = Math.max(0.02, Math.min(1, imp / maxImp));
      const dir = String(item.direction || "");
      const isTreeMode =
        mode === "tree_impurity" ||
        dir === "non_directional" ||
        dir === "impurity";
      const isGroupMode = dir === "categorical_group" || dir === "non_linear";
      const isInc =
        !isTreeMode &&
        !isGroupMode &&
        (dir === "positive" || dir === "increases_risk" || Number(item.signed_weight) > 0);
      const isNeg =
        !isTreeMode &&
        !isGroupMode &&
        (dir === "negative" || dir === "mitigates_risk" || Number(item.signed_weight) < 0);

      let color = "#F59E0B";
      let icon = "◆";
      if (isInc) {
        color = "#E11D48";
        icon = "▲";
      } else if (isNeg) {
        color = "#22D3EE";
        icon = "▼";
      } else if (isGroupMode) {
        color = "#A78BFA";
        icon = "◆";
      }

      return {
        rank: idx + 1,
        feature: String(item.feature || "feature"),
        importance: imp,
        pctText: `${pctVal}%`,
        ratio,
        color,
        icon,
        plainEnglish: String(item.plain_english || ""),
      };
    }),
  };
}

export function renderHorizontalImportanceSvgHtml(
  items = [],
  { mode = "coefficients", maxItems = 8, ariaLabel = "Global Feature Importance Horizontal Bar Chart" } = {}
) {
  const { rows } = buildHorizontalImportanceData(items, { mode, maxItems });
  if (rows.length === 0) return "";

  const width = 540;
  const rowH = 30;
  const padT = 22;
  const padB = 22;
  const labelW = 165;
  const rightValW = 62;
  const plotW = width - labelW - rightValW - 14;
  const height = padT + rows.length * rowH + padB;

  const gridHtml = [0, 0.25, 0.5, 0.75, 1].map((g) => {
    const x = labelW + g * plotW;
    return `
      <line x1="${x.toFixed(1)}" y1="${padT - 4}" x2="${x.toFixed(1)}" y2="${height - padB}" stroke="rgba(72,35,47,0.55)" stroke-dasharray="${g === 0 ? "none" : "3 3"}" />
      <text x="${x.toFixed(1)}" y="${height - 6}" text-anchor="middle" font-size="9" fill="#B9A5AB">${Math.round(g * 100)}%</text>
    `;
  }).join("");

  const barsHtml = rows.map((r, idx) => {
    const y = padT + idx * rowH;
    const barW = Math.max(4, r.ratio * plotW);
    const shortName = r.feature.length > 20 ? `${r.feature.slice(0, 18)}…` : r.feature;
    return `
      <g>
        <title>#${r.rank} ${escapeChartText(r.feature)}: ${r.pctText}${r.plainEnglish ? ` — ${escapeChartText(r.plainEnglish)}` : ""}</title>
        <text x="${labelW - 8}" y="${y + 17}" text-anchor="end" font-size="11" font-weight="700" fill="#FFF1F2">
          #${r.rank} ${escapeChartText(shortName)}
        </text>
        <rect x="${labelW}" y="${y + 5}" width="${plotW}" height="16" rx="4" fill="#100A0D" stroke="#3B1D28" stroke-width="1" />
        <rect x="${labelW}" y="${y + 5}" width="${barW.toFixed(1)}" height="16" rx="4" fill="${r.color}" fill-opacity="0.9" />
        <text x="${labelW + plotW + 8}" y="${y + 17}" text-anchor="start" font-size="10.5" font-weight="800" fill="#FFF1F2">
          ${r.icon} ${r.pctText}
        </text>
      </g>
    `;
  }).join("");

  return `
    <div class="xr-svg-chart-shell">
      <svg class="xr-svg-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeChartText(ariaLabel)}">
        <title>${escapeChartText(ariaLabel)}</title>
        <text x="${labelW}" y="13" font-size="9.5" font-weight="700" fill="#B9A5AB">Relative Global Influence (Normalized Scale)</text>
        ${gridHtml}
        ${barsHtml}
      </svg>
    </div>
  `;
}

/**
 * Pure geometry builder for Zero-Centered Bidirectional Attribution Chart (SHAP / LIME / Coeffs).
 */
export function buildDivergingAttributionData(factors = [], { maxItems = 8, decimals = 4 } = {}) {
  const slice = (factors || []).slice(0, maxItems);
  const maxAbs = Math.max(...slice.map((f) => Math.abs(Number(f.contribution || 0))), 0.0005);

  return {
    maxAbs,
    rows: slice.map((f) => {
      const val = Number(f.contribution || 0);
      const isPos = val > 0;
      const isNeg = val < 0;
      const ratio = Math.min(1, Math.abs(val) / maxAbs);
      return {
        feature: String(f.feature || "feature"),
        rule: f.rule ? String(f.rule) : "",
        contribution: val,
        formattedVal: `${isPos ? "+" : ""}${val.toFixed(decimals)}`,
        isPos,
        isNeg,
        ratio,
        color: isPos ? "#FB7185" : isNeg ? "#22D3EE" : "#94A3B8",
        icon: isPos ? "▲" : isNeg ? "▼" : "•",
        plainEnglish: String(f.plain_english || ""),
      };
    }),
  };
}

export function renderDivergingAttributionSvgHtml(
  factors = [],
  {
    maxItems = 8,
    decimals = 4,
    zeroLabel = "0.0",
    negativeLabel = "Mitigates (−)",
    positiveLabel = "Drivers (+)",
    ariaLabel = "Local Feature Contribution Chart",
  } = {}
) {
  const { maxAbs, rows } = buildDivergingAttributionData(factors, { maxItems, decimals });
  if (rows.length === 0) return "";

  const width = 560;
  const rowH = 30;
  const padT = 26;
  const padB = 24;
  const labelW = 158;
  const valColW = 74;
  const trackW = width - labelW - valColW - 14;
  const zeroX = labelW + trackW / 2;
  const halfW = trackW / 2;
  const height = padT + rows.length * rowH + padB;

  const barsHtml = rows.map((r, idx) => {
    const y = padT + idx * rowH;
    const barLen = Math.max(r.contribution === 0 ? 0 : 4, r.ratio * (halfW - 4));
    const barX = r.isNeg ? zeroX - barLen : zeroX;
    const shortName = (r.rule || r.feature).length > 21
      ? `${(r.rule || r.feature).slice(0, 19)}…`
      : (r.rule || r.feature);

    return `
      <g>
        <title>${escapeChartText(r.feature)}: ${r.formattedVal}${r.plainEnglish ? ` — ${escapeChartText(r.plainEnglish)}` : ""}</title>
        <text x="${labelW - 8}" y="${y + 18}" text-anchor="end" font-size="10.5" font-weight="700" fill="#FFF1F2">
          ${escapeChartText(shortName)}
        </text>
        <rect x="${labelW}" y="${y + 5}" width="${trackW}" height="16" rx="4" fill="#100A0D" stroke="#3B1D28" stroke-width="1" />
        ${
          barLen > 0
            ? `<rect x="${barX.toFixed(1)}" y="${y + 5}" width="${barLen.toFixed(1)}" height="16" rx="3" fill="${r.color}" fill-opacity="0.92" />`
            : ""
        }
        <text x="${labelW + trackW + 8}" y="${y + 18}" text-anchor="start" font-size="10" font-family="monospace" font-weight="800" fill="${r.color}">
          ${r.icon} ${r.formattedVal}
        </text>
      </g>
    `;
  }).join("");

  return `
    <div class="xr-svg-chart-shell">
      <svg class="xr-svg-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeChartText(ariaLabel)}">
        <title>${escapeChartText(ariaLabel)}</title>
        <text x="${zeroX - 6}" y="15" text-anchor="end" font-size="9" font-weight="700" fill="#22D3EE">← ${escapeChartText(negativeLabel)}</text>
        <text x="${zeroX + 6}" y="15" text-anchor="start" font-size="9" font-weight="700" fill="#FB7185">${escapeChartText(positiveLabel)} →</text>
        <line x1="${zeroX.toFixed(1)}" y1="${padT - 4}" x2="${zeroX.toFixed(1)}" y2="${height - padB}" stroke="#FFF1F2" stroke-opacity="0.55" stroke-dasharray="3 3" stroke-width="1.2" />
        <text x="${zeroX.toFixed(1)}" y="${height - 6}" text-anchor="middle" font-size="9" font-weight="700" fill="#B9A5AB">${escapeChartText(zeroLabel)}</text>
        <text x="${labelW}" y="${height - 6}" text-anchor="start" font-size="8.5" fill="#B9A5AB">−${maxAbs.toFixed(decimals > 2 ? 2 : decimals)}</text>
        <text x="${labelW + trackW}" y="${height - 6}" text-anchor="end" font-size="8.5" fill="#B9A5AB">+${maxAbs.toFixed(decimals > 2 ? 2 : decimals)}</text>
        ${barsHtml}
      </svg>
    </div>
  `;
}

/**
 * Pure geometry builder for Confusion Matrix heatmap cells.
 */
export function buildConfusionHeatmapData(labels = [], matrix = []) {
  return matrix.map((row, rIdx) => {
    const rowSum = Math.max(
      1,
      row.reduce((acc, v) => acc + Number(v || 0), 0)
    );
    return {
      actualLabel: String(labels[rIdx] ?? rIdx),
      rowSum,
      cells: row.map((rawCnt, cIdx) => {
        const count = Number(rawCnt || 0);
        const rowRatio = count / rowSum;
        const isDiag = rIdx === cIdx;
        const alpha = count === 0 ? 0.04 : (0.14 + rowRatio * 0.44).toFixed(2);
        const bgStyle = isDiag
          ? `rgba(16, 185, 129, ${alpha})`
          : count > 0
          ? `rgba(225, 29, 72, ${alpha})`
          : "rgba(16, 10, 13, 0.55)";
        return {
          predLabel: String(labels[cIdx] ?? cIdx),
          count,
          rowPct: (rowRatio * 100).toFixed(1),
          isDiag,
          bgStyle,
        };
      }),
    };
  });
}

/**
 * Regression Actual vs. Predicted scatter + Residuals vs. Predicted scatter SVG.
 */
export function renderRegressionScatterPairHtml(scatterPoints = [], { units = "Units", r2 = null, meanResidual = null } = {}) {
  if (!Array.isArray(scatterPoints) || scatterPoints.length === 0) {
    return `
      <div class="xr-eval-chart-card">
        <h4 class="xr-eval-chart-title">Holdout Scatter Plots Unavailable</h4>
        <p class="xr-eval-chart-sub">Insufficient regression holdout records to render scatter diagnostics.</p>
      </div>
    `;
  }

  const chartW = 390;
  const chartH = 260;
  const padL = 52;
  const padR = 20;
  const padT = 22;
  const padB = 46;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;

  const actualVals = scatterPoints.map((p) => Number(p.actual));
  const predVals = scatterPoints.map((p) => Number(p.predicted));
  const resVals = scatterPoints.map((p) => Number(p.residual ?? (Number(p.actual) - Number(p.predicted))));

  const allMin = Math.min(...actualVals, ...predVals);
  const allMax = Math.max(...actualVals, ...predVals);
  const span = allMax - allMin > 1e-9 ? allMax - allMin : 1;
  const midV = (allMin + allMax) / 2;

  const stemsAndDots = scatterPoints.map((p) => {
    const actual = Number(p.actual);
    const pred = Number(p.predicted);
    const res = Number(p.residual ?? (actual - pred));
    const cx = padL + ((actual - allMin) / span) * plotW;
    const cy = padT + (1 - (pred - allMin) / span) * plotH;
    const cyIdeal = padT + (1 - (actual - allMin) / span) * plotH;
    return `
      <line x1="${cx.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${cyIdeal.toFixed(1)}" stroke="rgba(34,211,238,0.28)" stroke-width="1" stroke-dasharray="2 2" />
      <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.3" fill="#FB7185" stroke="#E11D48" stroke-width="1.3" fill-opacity="0.88">
        <title>Actual: ${actual} | Predicted: ${pred} | Residual: ${res}</title>
      </circle>
    `;
  }).join("");

  // Residuals vs Predicted plot
  const pMin = Math.min(...predVals);
  const pMax = Math.max(...predVals);
  const pSpan = pMax - pMin > 1e-9 ? pMax - pMin : 1;
  const maxAbsRes = Math.max(...resVals.map((v) => Math.abs(v)), 1e-6);
  const zeroLineY = padT + plotH / 2;

  const resDots = scatterPoints.map((p) => {
    const pred = Number(p.predicted);
    const actual = Number(p.actual);
    const res = Number(p.residual ?? (actual - pred));
    const cx = padL + ((pred - pMin) / pSpan) * plotW;
    const cy = zeroLineY - (res / maxAbsRes) * (plotH / 2 - 6);
    const dotColor = res >= 0 ? "#FB7185" : "#22D3EE";
    return `
      <line x1="${cx.toFixed(1)}" y1="${zeroLineY.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="${dotColor}" stroke-opacity="0.35" stroke-width="1" />
      <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.1" fill="${dotColor}" stroke="#100A0D" stroke-width="1.2" fill-opacity="0.9">
        <title>Predicted: ${pred} | Residual (y - ŷ): ${res}</title>
      </circle>
    `;
  }).join("");

  return `
    <div class="xr-eval-chart-card">
      <div class="xr-eval-chart-header">
        <div>
          <h4 class="xr-eval-chart-title">Actual vs. Predicted Scatter</h4>
          <p class="xr-eval-chart-sub">R² = ${r2 !== null && r2 !== undefined ? Number(r2).toFixed(4) : "N/A"} · Dashed error stems show residual gap from y = x</p>
        </div>
        <span class="xr-badge xr-badge-accent">Holdout Parity</span>
      </div>
      <div class="xr-eval-svg-wrap">
        <svg class="xr-eval-svg" viewBox="0 0 ${chartW} ${chartH}" role="img" aria-label="Actual vs Predicted Scatter Plot">
          <title>Actual vs Predicted Scatter Plot</title>
          <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#100A0D" stroke="#48232F" stroke-width="1" />
          ${[0.25, 0.5, 0.75].map((g) => `
            <line x1="${padL + g * plotW}" y1="${padT}" x2="${padL + g * plotW}" y2="${padT + plotH}" stroke="rgba(72,35,47,0.45)" stroke-dasharray="3 3" />
            <line x1="${padL}" y1="${padT + (1 - g) * plotH}" x2="${padL + plotW}" y2="${padT + (1 - g) * plotH}" stroke="rgba(72,35,47,0.45)" stroke-dasharray="3 3" />
          `).join("")}
          <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT}" stroke="#22D3EE" stroke-dasharray="4 4" stroke-width="1.6" />
          ${stemsAndDots}
          <text x="${padL}" y="${padT + plotH + 14}" font-size="8.5" fill="#B9A5AB">${allMin.toFixed(1)}</text>
          <text x="${padL + plotW / 2}" y="${padT + plotH + 14}" text-anchor="middle" font-size="8.5" fill="#B9A5AB">${midV.toFixed(1)}</text>
          <text x="${padL + plotW}" y="${padT + plotH + 14}" text-anchor="end" font-size="8.5" fill="#B9A5AB">${allMax.toFixed(1)}</text>
          <text x="${padL - 5}" y="${padT + plotH}" text-anchor="end" font-size="8.5" fill="#B9A5AB">${allMin.toFixed(1)}</text>
          <text x="${padL - 5}" y="${padT + 8}" text-anchor="end" font-size="8.5" fill="#B9A5AB">${allMax.toFixed(1)}</text>
          <text x="${padL + plotW / 2}" y="${chartH - 7}" text-anchor="middle" font-size="10" fill="#B9A5AB">Actual Target (${escapeChartText(units)})</text>
          <text x="13" y="${padT + plotH / 2}" text-anchor="middle" font-size="10" fill="#B9A5AB" transform="rotate(-90 13 ${padT + plotH / 2})">Predicted Target</text>
        </svg>
      </div>
      <div class="xr-eval-chart-footer">
        <span class="xr-eval-legend-item"><span class="xr-eval-legend-dot" style="background:#FB7185"></span> Holdout Records</span>
        <span class="xr-eval-legend-item"><span class="xr-eval-legend-line" style="background:#22D3EE"></span> Ideal Parity (y = x)</span>
      </div>
    </div>

    <div class="xr-eval-chart-card">
      <div class="xr-eval-chart-header">
        <div>
          <h4 class="xr-eval-chart-title">Residuals vs. Predicted Plot</h4>
          <p class="xr-eval-chart-sub">Mean Residual = ${meanResidual ?? "0.0"} · Symmetric spread around e = 0 indicates unbiased fit</p>
        </div>
        <span class="xr-badge">Residual Variance</span>
      </div>
      <div class="xr-eval-svg-wrap">
        <svg class="xr-eval-svg" viewBox="0 0 ${chartW} ${chartH}" role="img" aria-label="Residuals vs Predicted Scatter Plot">
          <title>Residuals vs Predicted Scatter Plot</title>
          <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#100A0D" stroke="#48232F" stroke-width="1" />
          <line x1="${padL}" y1="${zeroLineY.toFixed(1)}" x2="${padL + plotW}" y2="${zeroLineY.toFixed(1)}" stroke="#FFF1F2" stroke-opacity="0.55" stroke-dasharray="4 4" stroke-width="1.4" />
          ${resDots}
          <text x="${padL - 5}" y="${padT + 8}" text-anchor="end" font-size="8.5" fill="#FB7185">+${maxAbsRes.toFixed(1)}</text>
          <text x="${padL - 5}" y="${zeroLineY + 3}" text-anchor="end" font-size="8.5" fill="#FFF1F2">0</text>
          <text x="${padL - 5}" y="${padT + plotH}" text-anchor="end" font-size="8.5" fill="#22D3EE">−${maxAbsRes.toFixed(1)}</text>
          <text x="${padL}" y="${padT + plotH + 14}" font-size="8.5" fill="#B9A5AB">${pMin.toFixed(1)}</text>
          <text x="${padL + plotW}" y="${padT + plotH + 14}" text-anchor="end" font-size="8.5" fill="#B9A5AB">${pMax.toFixed(1)}</text>
          <text x="${padL + plotW / 2}" y="${chartH - 7}" text-anchor="middle" font-size="10" fill="#B9A5AB">Predicted Value (${escapeChartText(units)})</text>
          <text x="13" y="${padT + plotH / 2}" text-anchor="middle" font-size="10" fill="#B9A5AB" transform="rotate(-90 13 ${padT + plotH / 2})">Residual (y − ŷ)</text>
        </svg>
      </div>
      <div class="xr-eval-chart-footer">
        <span class="xr-eval-legend-item"><span class="xr-eval-legend-dot" style="background:#FB7185"></span> Under-Predicted (+e)</span>
        <span class="xr-eval-legend-item"><span class="xr-eval-legend-dot" style="background:#22D3EE"></span> Over-Predicted (−e)</span>
      </div>
    </div>
  `;
}

/**
 * Crisp SVG Benchmark Comparison Chart with ±1 SD error whiskers and honest failed/skipped handling.
 */
export function renderBenchmarkComparisonSvgHtml(rows = [], activeDef = {}) {
  if (!Array.isArray(rows) || rows.length === 0) return "";
  const validVals = rows.filter((r) => r.val !== null).map((r) => r.val);
  const maxVal = validVals.length
    ? Math.max(...rows.map((r) => Math.max((r.val ?? 0) + (r.std ?? 0), 0)), 0.0001)
    : 1;
  const bestVal = validVals.length
    ? activeDef.lowerBetter
      ? Math.min(...validVals)
      : Math.max(...validVals)
    : null;

  const width = 680;
  const rowH = 44;
  const padT = 22;
  const padB = 26;
  const labelW = 195;
  const rightColW = 148;
  const plotW = width - labelW - rightColW - 14;
  const height = padT + rows.length * rowH + padB;

  const gridLines = [0, 0.25, 0.5, 0.75, 1].map((g) => {
    const x = labelW + g * plotW;
    const tickVal = maxVal * g;
    const tickTxt =
      activeDef.source === "latency"
        ? `${tickVal.toFixed(0)}ms`
        : tickVal.toFixed(2);
    return `
      <line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${height - padB}" stroke="rgba(72,35,47,0.5)" stroke-dasharray="${g === 0 ? "none" : "3 3"}" />
      <text x="${x.toFixed(1)}" y="${height - 7}" text-anchor="middle" font-size="9" fill="#B9A5AB">${tickTxt}</text>
    `;
  }).join("");

  const barsHtml = rows.map((row, idx) => {
    const y = padT + idx * rowH;
    const modelLabel = String(row.displayName || row.cand?.model_name || row.cand?.model_type || "Model");
    const isLinear = row.cand?.model_family === "linear";
    const barColor = isLinear ? "#38BDF8" : "#E11D48";
    const isWinner = row.val !== null && bestVal !== null && Math.abs(row.val - bestVal) < 1e-9;

    if (row.val === null) {
      return `
        <g>
          <text x="${labelW - 10}" y="${y + 24}" text-anchor="end" font-size="11" font-weight="700" fill="#B9A5AB">${escapeChartText(modelLabel)}</text>
          <rect x="${labelW}" y="${y + 10}" width="${plotW}" height="20" rx="5" fill="#100A0D" stroke="#48232F" stroke-dasharray="4 3" />
          <text x="${labelW + 12}" y="${y + 24}" font-size="10" font-weight="700" fill="#FDA4AF">Unavailable (${escapeChartText(row.cand?.status || "N/A")})</text>
          <text x="${labelW + plotW + 10}" y="${y + 24}" font-size="10.5" font-family="monospace" fill="#94A3B8">N/A</text>
        </g>
      `;
    }

    const barFrac = Math.max(0.03, Math.min(1, Math.max(row.val, 0) / maxVal));
    const barW = barFrac * plotW;
    const valStr =
      activeDef.source === "latency"
        ? `${row.val.toFixed(2)} ms`
        : row.std !== null
        ? `${row.val.toFixed(4)} ± ${row.std.toFixed(4)}`
        : row.val.toFixed(4);

    let whiskerHtml = "";
    if (row.std !== null && row.std > 0) {
      const lowX = labelW + Math.max(0, (row.val - row.std) / maxVal) * plotW;
      const highX = labelW + Math.min(1, (row.val + row.std) / maxVal) * plotW;
      whiskerHtml = `
        <line x1="${lowX.toFixed(1)}" y1="${y + 20}" x2="${highX.toFixed(1)}" y2="${y + 20}" stroke="#FFF1F2" stroke-width="1.8" />
        <line x1="${lowX.toFixed(1)}" y1="${y + 15}" x2="${lowX.toFixed(1)}" y2="${y + 25}" stroke="#FFF1F2" stroke-width="1.6" />
        <line x1="${highX.toFixed(1)}" y1="${y + 15}" x2="${highX.toFixed(1)}" y2="${y + 25}" stroke="#FFF1F2" stroke-width="1.6" />
      `;
    }

    return `
      <g>
        <title>${escapeChartText(modelLabel)}: ${escapeChartText(valStr)}</title>
        <text x="${labelW - 10}" y="${y + 24}" text-anchor="end" font-size="11" font-weight="700" fill="#FFF1F2">${escapeChartText(modelLabel)}</text>
        <rect x="${labelW}" y="${y + 10}" width="${plotW}" height="20" rx="5" fill="#100A0D" stroke="#3B1D28" stroke-width="1" />
        <rect x="${labelW}" y="${y + 10}" width="${barW.toFixed(1)}" height="20" rx="5" fill="${barColor}" fill-opacity="${isWinner ? "0.95" : "0.75"}" />
        ${whiskerHtml}
        <text x="${labelW + plotW + 10}" y="${y + 24}" font-size="10.5" font-family="monospace" font-weight="800" fill="${isWinner ? "#34D399" : "#FFF1F2"}">
          ${isWinner ? "★ " : ""}${escapeChartText(valStr)}
        </text>
      </g>
    `;
  }).join("");

  return `
    <div class="xr-svg-chart-shell">
      <svg class="xr-svg-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Benchmark Model Comparison Bar Chart">
        <title>Benchmark Comparison — ${escapeChartText(activeDef.label || "Metric")}</title>
        <text x="${labelW}" y="14" font-size="9.5" font-weight="700" fill="#B9A5AB">${escapeChartText(activeDef.label || "Metric")} ${rows.some((r) => r.std !== null) ? "(bars = mean, whiskers = ±1 SD)" : ""}</text>
        ${gridLines}
        ${barsHtml}
      </svg>
    </div>
  `;
}

/**
 * Signed SVG bar histogram for regression holdout residuals (e = y - y_hat).
 */
export function renderResidualHistogramSvgHtml(resHist = [], { meanResidual = null } = {}) {
  if (!Array.isArray(resHist) || resHist.length === 0) {
    return `
      <div style="padding:1.25rem;text-align:center;color:#B9A5AB;font-size:0.84rem">
        Residual histogram unavailable for this run.
      </div>
    `;
  }
  const maxCnt = Math.max(1, ...resHist.map((b) => Number(b.count || 0)));
  const width = 390;
  const rowH = 26;
  const padT = 16;
  const padB = 18;
  const labelW = 136;
  const rightW = 54;
  const plotW = width - labelW - rightW - 10;
  const height = padT + resHist.length * rowH + padB;

  const bars = resHist.map((b, idx) => {
    const cnt = Number(b.count || 0);
    const ratio = cnt / maxCnt;
    const barW = cnt === 0 ? 0 : Math.max(4, ratio * plotW);
    const y = padT + idx * rowH;
    const midBin =
      b.bin_start != null && b.bin_end != null
        ? (Number(b.bin_start) + Number(b.bin_end)) / 2
        : 0;
    const fill = midBin < 0 ? "#22D3EE" : "#FB7185";
    const rangeTxt = b.rangeLabel || b.range || `${b.bin_start} to ${b.bin_end}`;
    return `
      <g>
        <title>Bin [${escapeChartText(rangeTxt)}]: ${cnt} rows</title>
        <text x="${labelW - 6}" y="${y + 16}" text-anchor="end" font-size="9.2" font-family="monospace" fill="#FFF1F2">
          ${escapeChartText(rangeTxt)}
        </text>
        <rect x="${labelW}" y="${y + 4}" width="${plotW}" height="15" rx="3" fill="#100A0D" stroke="#3B1D28" stroke-width="1" />
        ${
          barW > 0
            ? `<rect x="${labelW}" y="${y + 4}" width="${barW.toFixed(1)}" height="15" rx="3" fill="${fill}" fill-opacity="0.88" />`
            : ""
        }
        <text x="${labelW + plotW + 6}" y="${y + 16}" font-size="9.5" font-weight="700" fill="#FFF1F2">${cnt}</text>
      </g>
    `;
  }).join("");

  return `
    <div class="xr-svg-chart-shell">
      <svg class="xr-svg-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Residual Distribution Histogram">
        <title>Residual Distribution Histogram (Mean bias: ${escapeChartText(meanResidual ?? "0.0")})</title>
        ${bars}
        <text x="${labelW}" y="${height - 4}" font-size="8.5" fill="#22D3EE">Cyan: −e (Over-pred)</text>
        <text x="${labelW + plotW}" y="${height - 4}" text-anchor="end" font-size="8.5" fill="#FB7185">Crimson: +e (Under-pred)</text>
      </svg>
    </div>
  `;
}

/**
 * Pure geometry builder for ROC, PR, and Calibration curves (with optional sample-count bars).
 */
export function buildClassificationCurveGeometry({
  type,
  points = [],
  chartW = 380,
  chartH = 250,
  padL = 48,
  padR = 20,
  padT = 22,
  padB = 44,
}) {
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;
  const maxBinCnt =
    type === "calibration"
      ? Math.max(1, ...points.map((b) => Number(b.count || 0)))
      : 1;

  const coords = (points || []).map((pt) => {
    let rawX = 0;
    let rawY = 0;
    if (type === "roc") {
      rawX = Number(pt.fpr || 0);
      rawY = Number(pt.tpr || 0);
    } else if (type === "pr") {
      rawX = Number(pt.recall || 0);
      rawY = Number(pt.precision || 0);
    } else {
      rawX = Number(pt.mean_predicted_prob ?? 0);
      rawY = Number(pt.observed_positive_rate ?? 0);
    }
    const cx = padL + Math.max(0, Math.min(1, rawX)) * plotW;
    const cy = padT + (1 - Math.max(0, Math.min(1, rawY))) * plotH;
    const binHeight =
      type === "calibration"
        ? (Number(pt.count || 0) / maxBinCnt) * (plotH * 0.28)
        : 0;
    return { pt, cx, cy, binHeight };
  });

  const polyPoints = coords.map((c) => `${c.cx.toFixed(1)},${c.cy.toFixed(1)}`).join(" ");
  let areaPoints = "";
  if (coords.length >= 2) {
    const firstX = coords[0].cx.toFixed(1);
    const lastX = coords[coords.length - 1].cx.toFixed(1);
    const baseY = (padT + plotH).toFixed(1);
    areaPoints = `${firstX},${baseY} ${polyPoints} ${lastX},${baseY}`;
  }

  return { chartW, chartH, padL, padR, padT, padB, plotW, plotH, coords, polyPoints, areaPoints };
}
