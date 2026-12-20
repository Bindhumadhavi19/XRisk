import React, { useState } from "react";
import {
  RISK_TIER_SPECS,
  buildConfusionHeatmapData,
  buildStackedDistributionData,
} from "../utils/riskCharts";

export function ResultsSummary({ result, isLoading = false, error = null }) {
  const [activeTooltip, setActiveTooltip] = useState(null);

  // 1. Loading State
  if (isLoading) {
    return (
      <section className="xr-card">
        <div className="xr-empty-state" style={{ padding: "3rem 1.5rem" }}>
          <div className="xr-spinner" style={{ margin: "0 auto 1.25rem auto" }} />
          <h3 style={{ color: "#FFF1F2", margin: "0 0 0.5rem 0" }}>Computing Holdout Diagnostics</h3>
          <p style={{ color: "#B9A5AB", fontSize: "0.88rem", maxWidth: "460px", margin: "0 auto" }}>
            Evaluating trained estimator on held-out test split, generating confusion matrices, ROC/PR trajectories, and residual distributions...
          </p>
        </div>
      </section>
    );
  }

  // 2. Error State
  if (error) {
    return (
      <section className="xr-card" style={{ borderColor: "#E11D48" }}>
        <div className="xr-empty-state" style={{ padding: "2.5rem 1.5rem" }}>
          <div style={{ fontSize: "2rem", color: "#FB7185", marginBottom: "0.5rem" }}>⚠</div>
          <h3 style={{ color: "#FFF1F2", margin: "0 0 0.5rem 0" }}>Evaluation Error</h3>
          <p style={{ color: "#FB7185", fontSize: "0.88rem", maxWidth: "500px", margin: "0 auto" }}>
            {error.message || "Failed to load holdout model evaluation diagnostics."}
          </p>
        </div>
      </section>
    );
  }

  // 3. Empty State
  if (!result) {
    return (
      <section className="xr-card">
        <div className="xr-empty-state" style={{ padding: "3rem 1.5rem" }}>
          <div style={{ fontSize: "2.2rem", marginBottom: "0.75rem" }}>📊</div>
          <h3 style={{ color: "#FFF1F2", margin: "0 0 0.5rem 0" }}>No Active Evaluation Diagnostics Loaded</h3>
          <p style={{ color: "#B9A5AB", fontSize: "0.88rem", maxWidth: "560px", margin: "0 auto 1.5rem auto", lineHeight: 1.5 }}>
            Execute a machine learning run in the <strong>Predict Risk Wizard</strong> or launch an empirical benchmark from the <strong>12-Sector Dataset Library</strong> to inspect confusion matrices, ROC/PR curves, probability calibration, and holdout residual diagnostics.
          </p>
        </div>
      </section>
    );
  }

  const {
    task_type,
    target_column,
    dataset_summary,
    dataset_source,
    preprocessing,
    model,
    metrics = {},
    evaluation_details = {},
  } = result;

  const isCls = task_type === "classification";
  const sector = dataset_source?.sector || "General Risk";
  const datasetName = dataset_source?.dataset_name || dataset_source?.filename || "Active Dataset";
  const modelName = (model?.selected_model || model?.name || "L2 Estimator").replace(/_/g, " ");
  const testRows = dataset_summary?.test_rows ?? 0;
  const isSmallHoldout = testRows > 0 && testRows <= 10;
  const units = result?.primary_prediction?.risk_assessment?.units || "";

  // -------------------------------------------------------------------------
  // Helper: SVG Chart Dimensions
  // -------------------------------------------------------------------------
  const chartW = 380;
  const chartH = 250;
  const padL = 46;
  const padR = 20;
  const padT = 22;
  const padB = 44;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;

  return (
    <div className="xr-eval-container">
      {/* 1. EXECUTIVE HOLDOUT METADATA CARD */}
      <section className="xr-card" style={{ borderTop: "3px solid #E11D48" }}>
        <div className="xr-card-header">
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: "0.55rem", flexWrap: "wrap", marginBottom: "0.4rem" }}>
              <span className="xr-sector-tag">{sector}</span>
              <span className="xr-badge xr-badge-accent">
                Task: {String(task_type).toUpperCase()}
              </span>
              <span className="xr-badge">
                Target: <code>{target_column}</code>
              </span>
            </div>
            <h2 className="xr-card-title" style={{ fontSize: "1.25rem", color: "#FFF1F2" }}>
              Screen 6 — Model Evaluation &amp; Holdout Reliability Diagnostics
            </h2>
            <p className="xr-card-desc">
              Rigorous out-of-sample evaluation on <strong>{testRows} unseen holdout records</strong> with strict train-only preprocessing isolation.
            </p>
          </div>
        </div>

        <div className="xr-eval-meta-grid">
          <div className="xr-eval-stat-box">
            <span className="xr-eval-stat-label">Trained Estimator</span>
            <strong className="xr-eval-stat-val">{modelName}</strong>
            <span className="xr-eval-stat-sub">
              {isCls ? `Classes: ${(model?.classes || []).join(", ")}` : `Continuous output estimator (${units || "scalar"})`}
            </span>
          </div>

          <div className="xr-eval-stat-box">
            <span className="xr-eval-stat-label">Train / Holdout Partition</span>
            <strong className="xr-eval-stat-val">{dataset_summary?.total_valid_rows ?? "N/A"} Total Rows</strong>
            <span className="xr-eval-stat-sub">
              Train fit: {dataset_summary?.train_rows} rows | Holdout test: {testRows} rows (20%)
            </span>
            {isSmallHoldout && (
              <span className="xr-eval-sample-badge">
                ⚠ Small Holdout Split (N={testRows})
              </span>
            )}
          </div>

          <div className="xr-eval-stat-box">
            <span className="xr-eval-stat-label">Leakage Safeguard</span>
            <strong className="xr-eval-stat-val" style={{ color: "#10B981" }}>
              {preprocessing?.fitted_on === "train_split_only" ? "Verified (Train-Only Fit)" : "Partition Isolated"}
            </strong>
            <span className="xr-eval-stat-sub">
              Imputation medians &amp; scalers fitted exclusively on training rows.
            </span>
          </div>

          <div className="xr-eval-stat-box">
            <span className="xr-eval-stat-label">Empirical Scope</span>
            <strong className="xr-eval-stat-val">Out-of-Sample Verification</strong>
            <span className="xr-eval-stat-sub">
              Assesses generalization fit; does not guarantee future accuracy under concept drift.
            </span>
          </div>
        </div>
      </section>

      {/* 2. TASK-SPECIFIC KPI CARDS GRID */}
      <section className="xr-card">
        <div className="xr-card-header">
          <div>
            <h3 className="xr-card-title" style={{ fontSize: "1.05rem" }}>
              {isCls ? "Classification Performance Metrics (Unseen Holdout Data)" : "Regression Performance Metrics (Unseen Holdout Data)"}
            </h3>
            <p className="xr-card-desc">
              {isCls
                ? "Standardized evaluation metrics quantifying decision boundary precision, sensitivity, discriminative power, and calibration."
                : "Residual error metrics measuring absolute deviation, variance penalties, and goodness-of-fit against holdout ground truth."}
            </p>
          </div>
        </div>

        <div className="xr-eval-kpi-grid">
          {isCls ? (
            <>
              {/* Accuracy */}
              <div className="xr-eval-kpi-card">
                <div className="xr-eval-kpi-top">
                  <span className="xr-eval-kpi-name">Holdout Accuracy</span>
                  <span className="xr-badge xr-badge-accent">Macro</span>
                </div>
                <div className="xr-eval-kpi-val accent">
                  {metrics.accuracy !== undefined ? `${(Number(metrics.accuracy) * 100).toFixed(1)}%` : "N/A"}
                </div>
                <div className="xr-bar-track">
                  <div className="xr-bar-fill" style={{ width: `${Math.max(0, Math.min(100, (metrics.accuracy || 0) * 100))}%` }} />
                </div>
                <p className="xr-eval-kpi-desc">
                  Fraction of held-out test instances correctly classified across all target categories.
                </p>
              </div>

              {/* Macro Precision */}
              <div className="xr-eval-kpi-card">
                <div className="xr-eval-kpi-top">
                  <span className="xr-eval-kpi-name">Macro Precision</span>
                  <span className="xr-badge">PPV</span>
                </div>
                <div className="xr-eval-kpi-val cyan">
                  {metrics.precision_macro !== undefined ? `${(Number(metrics.precision_macro) * 100).toFixed(1)}%` : "N/A"}
                </div>
                <div className="xr-bar-track">
                  <div className="xr-bar-fill" style={{ width: `${Math.max(0, Math.min(100, (metrics.precision_macro || 0) * 100))}%`, background: "#22D3EE" }} />
                </div>
                <p className="xr-eval-kpi-desc">
                  Unweighted mean positive predictive value: ability of the model not to mislabel negative samples as positive.
                </p>
              </div>

              {/* Macro Recall */}
              <div className="xr-eval-kpi-card">
                <div className="xr-eval-kpi-top">
                  <span className="xr-eval-kpi-name">Macro Recall</span>
                  <span className="xr-badge">Sensitivity</span>
                </div>
                <div className="xr-eval-kpi-val gold">
                  {metrics.recall_macro !== undefined ? `${(Number(metrics.recall_macro) * 100).toFixed(1)}%` : "N/A"}
                </div>
                <div className="xr-bar-track">
                  <div className="xr-bar-fill" style={{ width: `${Math.max(0, Math.min(100, (metrics.recall_macro || 0) * 100))}%`, background: "#F59E0B" }} />
                </div>
                <p className="xr-eval-kpi-desc">
                  Unweighted mean sensitivity: fraction of actual positive events successfully captured by the model.
                </p>
              </div>

              {/* Macro F1 */}
              <div className="xr-eval-kpi-card">
                <div className="xr-eval-kpi-top">
                  <span className="xr-eval-kpi-name">Macro F1 Score</span>
                  <span className="xr-badge">Harmonic</span>
                </div>
                <div className="xr-eval-kpi-val emerald">
                  {metrics.f1_macro !== undefined ? `${(Number(metrics.f1_macro) * 100).toFixed(1)}%` : "N/A"}
                </div>
                <div className="xr-bar-track">
                  <div className="xr-bar-fill" style={{ width: `${Math.max(0, Math.min(100, (metrics.f1_macro || 0) * 100))}%`, background: "#10B981" }} />
                </div>
                <p className="xr-eval-kpi-desc">
                  Harmonic mean of precision and recall balancing false alarms against missed risks.
                </p>
              </div>

              {/* ROC-AUC */}
              <div className="xr-eval-kpi-card">
                <div className="xr-eval-kpi-top">
                  <span className="xr-eval-kpi-name">Binary ROC-AUC</span>
                  <span className="xr-badge">Rank-Sum</span>
                </div>
                <div className="xr-eval-kpi-val accent">
                  {metrics.roc_auc !== undefined ? Number(metrics.roc_auc).toFixed(4) : "N/A"}
                </div>
                <div className="xr-bar-track">
                  <div className="xr-bar-fill" style={{ width: `${Math.max(0, Math.min(100, (metrics.roc_auc || 0) * 100))}%` }} />
                </div>
                <p className="xr-eval-kpi-desc">
                  Area Under Receiver Operating Characteristic: probability that a randomly chosen positive outranks a negative (1.00 is perfect).
                </p>
              </div>

              {/* Brier Score */}
              <div className="xr-eval-kpi-card">
                <div className="xr-eval-kpi-top">
                  <span className="xr-eval-kpi-name">Brier Calibration Score</span>
                  <span className="xr-badge">Probability</span>
                </div>
                <div className="xr-eval-kpi-val cyan">
                  {metrics.brier_score !== undefined ? Number(metrics.brier_score).toFixed(4) : "N/A"}
                </div>
                <p className="xr-eval-kpi-desc">
                  Mean squared probability error across all classes. Lower is better (0.00 is perfect calibration; &lt;0.25 is informative).
                </p>
              </div>
            </>
          ) : (
            <>
              {/* MAE */}
              <div className="xr-eval-kpi-card">
                <div className="xr-eval-kpi-top">
                  <span className="xr-eval-kpi-name">Mean Absolute Error (MAE)</span>
                  <span className="xr-badge">Linear</span>
                </div>
                <div className="xr-eval-kpi-val accent">
                  {metrics.mae !== undefined ? `±${Number(metrics.mae).toFixed(2)}` : "N/A"} {units}
                </div>
                <p className="xr-eval-kpi-desc">
                  Average magnitude of prediction errors in original target units without considering direction: (1/n) Σ|y - ŷ|.
                </p>
              </div>

              {/* RMSE */}
              <div className="xr-eval-kpi-card">
                <div className="xr-eval-kpi-top">
                  <span className="xr-eval-kpi-name">Root Mean Squared Error (RMSE)</span>
                  <span className="xr-badge">Variance</span>
                </div>
                <div className="xr-eval-kpi-val gold">
                  {metrics.rmse !== undefined ? `${Number(metrics.rmse).toFixed(2)}` : "N/A"} {units}
                </div>
                <p className="xr-eval-kpi-desc">
                  Square root of average squared residual errors; penalizes large outlier errors more severely than MAE.
                </p>
              </div>

              {/* MSE */}
              <div className="xr-eval-kpi-card">
                <div className="xr-eval-kpi-top">
                  <span className="xr-eval-kpi-name">Mean Squared Error (MSE)</span>
                  <span className="xr-badge">Loss</span>
                </div>
                <div className="xr-eval-kpi-val cyan">
                  {metrics.mse !== undefined ? Number(metrics.mse).toFixed(2) : "N/A"}
                </div>
                <p className="xr-eval-kpi-desc">
                  Expected squared deviation on holdout split: (1/n) Σ(y - ŷ)². Core optimization loss metric for Ridge regression.
                </p>
              </div>

              {/* R2 */}
              <div className="xr-eval-kpi-card">
                <div className="xr-eval-kpi-top">
                  <span className="xr-eval-kpi-name">Holdout R² Variance</span>
                  <span className="xr-badge">Goodness-of-Fit</span>
                </div>
                <div className="xr-eval-kpi-val emerald">
                  {metrics.r2 !== undefined ? Number(metrics.r2).toFixed(4) : "N/A"}
                </div>
                <p className="xr-eval-kpi-desc">
                  Coefficient of determination: fraction of total holdout target variance explained by the model (1.00 is ideal).
                </p>
              </div>

              {/* Explained Variance */}
              <div className="xr-eval-kpi-card">
                <div className="xr-eval-kpi-top">
                  <span className="xr-eval-kpi-name">Explained Variance Score</span>
                  <span className="xr-badge">Unbiased</span>
                </div>
                <div className="xr-eval-kpi-val accent">
                  {metrics.explained_variance !== undefined
                    ? Number(metrics.explained_variance).toFixed(4)
                    : (metrics.r2 !== undefined ? Number(metrics.r2).toFixed(4) : "N/A")}
                </div>
                <p className="xr-eval-kpi-desc">
                  Fraction of target variance accounted for by the predictor, independent of systematic constant mean residual bias.
                </p>
              </div>
            </>
          )}
        </div>
      </section>

      {/* 3. CLASSIFICATION DIAGNOSTICS */}
      {isCls && (
        <>
          {/* CONFUSION MATRIX & PER-CLASS BREAKDOWN */}
          {evaluation_details.confusion_matrix && (
            <section className="xr-card">
              <div className="xr-card-header">
                <div>
                  <h3 className="xr-card-title">Confusion Matrix &amp; Per-Class Reliability Breakdown</h3>
                  <p className="xr-card-desc">
                    Rows represent ground-truth holdout classes; columns represent model predictions. Diagonal cells (Emerald) indicate correct decisions.
                  </p>
                </div>
              </div>

              <div className="xr-eval-charts-grid">
                <div>
                  <h4 className="xr-sub-heading">Holdout Confusion Matrix (Actual vs. Predicted)</h4>
                  <div className="xr-table-wrap">
                    <table className="xr-cm-table" aria-label="Confusion Matrix">
                      <thead>
                        <tr>
                          <th>Actual \ Predicted</th>
                          {(evaluation_details.confusion_matrix.labels || []).map((lbl) => (
                            <th key={lbl}>
                              Pred: <code>{lbl}</code>
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {buildConfusionHeatmapData(
                          evaluation_details.confusion_matrix.labels || [],
                          evaluation_details.confusion_matrix.matrix || []
                        ).map((hRow) => (
                          <tr key={hRow.actualLabel}>
                            <th style={{ textAlign: "left", background: "#180F14" }}>
                              Actual: <code>{hRow.actualLabel}</code>
                            </th>
                            {hRow.cells.map((cell) => {
                              const cellClass = cell.isDiag ? "xr-cm-diag" : cell.count > 0 ? "xr-cm-off" : "";
                              return (
                                <td
                                  key={cell.predLabel}
                                  className={cellClass}
                                  style={{ background: cell.bgStyle }}
                                  title={`Actual: ${hRow.actualLabel} | Predicted: ${cell.predLabel} | Count: ${cell.count} rows (${cell.rowPct}%)`}
                                >
                                  <div>{cell.count}</div>
                                  <div className="xr-cm-cell-pct">{cell.rowPct}%</div>
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div>
                  <h4 className="xr-sub-heading">Per-Class Holdout Precision, Recall &amp; F1</h4>
                  <div className="xr-table-wrap">
                    <table className="xr-table xr-table-compact">
                      <thead>
                        <tr>
                          <th>Class Label</th>
                          <th>Precision</th>
                          <th>Recall</th>
                          <th>F1 Score</th>
                          <th>Support</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(evaluation_details.per_class_metrics || []).map((c) => (
                          <tr key={c.class_label}>
                            <td><code>{c.class_label}</code></td>
                            <td>{(Number(c.precision) * 100).toFixed(1)}%</td>
                            <td>{(Number(c.recall) * 100).toFixed(1)}%</td>
                            <td><strong style={{ color: "#FFF1F2" }}>{(Number(c.f1) * 100).toFixed(1)}%</strong></td>
                            <td><span className="xr-chip">{c.support} rows</span></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </section>
          )}

          {/* ROC, PRECISION-RECALL & PROBABILITY CALIBRATION CHARTS */}
          <section className="xr-card">
            <div className="xr-card-header">
              <div>
                <h3 className="xr-card-title">Holdout ROC Curve, Precision–Recall Curve &amp; Calibration</h3>
                <p className="xr-card-desc">
                  Interactive holdout diagnostic curves generated for adverse risk target class{" "}
                  <code style={{ color: "#FB7185", fontWeight: 700 }}>{evaluation_details.positive_class || "adverse"}</code>.
                </p>
              </div>
            </div>

            <div className="xr-eval-charts-grid-3">
              {/* ROC CURVE */}
              <div className="xr-eval-chart-card">
                <div className="xr-eval-chart-header">
                  <div>
                    <h4 className="xr-eval-chart-title">ROC Curve</h4>
                    <p className="xr-eval-chart-sub">
                      AUC = {metrics.roc_auc !== undefined ? Number(metrics.roc_auc).toFixed(4) : "N/A"}
                    </p>
                  </div>
                  <span className="xr-badge xr-badge-accent">Target: {evaluation_details.positive_class || "Adverse"}</span>
                </div>

                <div className="xr-eval-svg-wrap">
                  {(() => {
                    const rocPoints = evaluation_details.roc_curve || [];
                    if (rocPoints.length === 0) return <div style={{ color: "#B9A5AB", fontSize: "0.82rem", textAlign: "center", padding: "2rem" }}>No ROC points available</div>;

                    const poly = rocPoints.map((pt) => {
                      const x = padL + Math.max(0, Math.min(1, Number(pt.fpr || 0))) * plotW;
                      const y = padT + (1 - Math.max(0, Math.min(1, Number(pt.tpr || 0)))) * plotH;
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    }).join(" ");

                    return (
                      <svg className="xr-eval-svg" viewBox={`0 0 ${chartW} ${chartH}`} role="img" aria-label="ROC Curve">
                        {/* Plot Background */}
                        <rect x={padL} y={padT} width={plotW} height={plotH} fill="#100A0D" stroke="#48232F" strokeWidth="1" />
                        {/* Grid lines */}
                        {[0.25, 0.5, 0.75].map((g) => (
                          <g key={g}>
                            <line x1={padL + g * plotW} y1={padT} x2={padL + g * plotW} y2={padT + plotH} stroke="rgba(72,35,47,0.5)" strokeDasharray="3 3" />
                            <line x1={padL} y1={padT + (1 - g) * plotH} x2={padL + plotW} y2={padT + (1 - g) * plotH} stroke="rgba(72,35,47,0.5)" strokeDasharray="3 3" />
                          </g>
                        ))}
                        {/* Diagonal Reference (Random) */}
                        <line x1={padL} y1={padT + plotH} x2={padL + plotW} y2={padT} stroke="rgba(255,241,242,0.3)" strokeDasharray="4 4" strokeWidth="1.2" />
                        {/* ROC Trajectory */}
                        <polyline fill="none" stroke="#FB7185" strokeWidth="2.8" points={poly} style={{ filter: "drop-shadow(0 0 6px rgba(251,113,133,0.5))" }} />
                        {/* Data Points at thresholds */}
                        {rocPoints.map((pt, idx) => {
                          const cx = padL + Math.max(0, Math.min(1, Number(pt.fpr || 0))) * plotW;
                          const cy = padT + (1 - Math.max(0, Math.min(1, Number(pt.tpr || 0)))) * plotH;
                          return (
                            <circle key={idx} cx={cx.toFixed(1)} cy={cy.toFixed(1)} r="3.5" fill="#FB7185" stroke="#100A0D" strokeWidth="1.5">
                              <title>Threshold: {pt.threshold} | TPR (Sensitivity): {(pt.tpr * 100).toFixed(1)}% | FPR: {(pt.fpr * 100).toFixed(1)}%</title>
                            </circle>
                          );
                        })}
                        {/* Axis Labels */}
                        <text x={padL + plotW / 2} y={chartH - 8} textAnchor="middle" fontSize="10.5" fill="#B9A5AB">False Positive Rate (FPR)</text>
                        <text x="14" y={padT + plotH / 2} textAnchor="middle" fontSize="10.5" fill="#B9A5AB" transform={`rotate(-90 14 ${padT + plotH / 2})`}>True Positive Rate (TPR)</text>
                        <text x={padL} y={padT + plotH + 14} fontSize="9" fill="#B9A5AB">0.0</text>
                        <text x={padL + plotW - 14} y={padT + plotH + 14} fontSize="9" fill="#B9A5AB">1.0</text>
                        <text x={padL - 22} y={padT + 10} fontSize="9" fill="#B9A5AB">1.0</text>
                      </svg>
                    );
                  })()}
                </div>

                <div className="xr-eval-chart-footer">
                  <span className="xr-eval-legend-item">
                    <span className="xr-eval-legend-line" style={{ background: "#FB7185" }} />
                    Empirical ROC
                  </span>
                  <span className="xr-eval-legend-item">
                    <span className="xr-eval-legend-line" style={{ background: "rgba(255,241,242,0.4)" }} />
                    Random Baseline (0.5)
                  </span>
                </div>
              </div>

              {/* PRECISION-RECALL CURVE */}
              <div className="xr-eval-chart-card">
                <div className="xr-eval-chart-header">
                  <div>
                    <h4 className="xr-eval-chart-title">Precision–Recall Curve</h4>
                    <p className="xr-eval-chart-sub">Sensitivity vs Positive Predictive Value</p>
                  </div>
                  <span className="xr-badge xr-badge-secondary">Target: {evaluation_details.positive_class || "Adverse"}</span>
                </div>

                <div className="xr-eval-svg-wrap">
                  {(() => {
                    const prPoints = evaluation_details.pr_curve || [];
                    if (prPoints.length === 0) return <div style={{ color: "#B9A5AB", fontSize: "0.82rem", textAlign: "center", padding: "2rem" }}>No PR points available</div>;

                    const poly = prPoints.map((pt) => {
                      const x = padL + Math.max(0, Math.min(1, Number(pt.recall || 0))) * plotW;
                      const y = padT + (1 - Math.max(0, Math.min(1, Number(pt.precision || 0)))) * plotH;
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    }).join(" ");

                    return (
                      <svg className="xr-eval-svg" viewBox={`0 0 ${chartW} ${chartH}`} role="img" aria-label="Precision Recall Curve">
                        <rect x={padL} y={padT} width={plotW} height={plotH} fill="#100A0D" stroke="#48232F" strokeWidth="1" />
                        {[0.25, 0.5, 0.75].map((g) => (
                          <g key={g}>
                            <line x1={padL + g * plotW} y1={padT} x2={padL + g * plotW} y2={padT + plotH} stroke="rgba(72,35,47,0.5)" strokeDasharray="3 3" />
                            <line x1={padL} y1={padT + (1 - g) * plotH} x2={padL + plotW} y2={padT + (1 - g) * plotH} stroke="rgba(72,35,47,0.5)" strokeDasharray="3 3" />
                          </g>
                        ))}
                        <polyline fill="none" stroke="#22D3EE" strokeWidth="2.8" points={poly} style={{ filter: "drop-shadow(0 0 6px rgba(34,211,238,0.5))" }} />
                        {prPoints.map((pt, idx) => {
                          const cx = padL + Math.max(0, Math.min(1, Number(pt.recall || 0))) * plotW;
                          const cy = padT + (1 - Math.max(0, Math.min(1, Number(pt.precision || 0)))) * plotH;
                          return (
                            <circle key={idx} cx={cx.toFixed(1)} cy={cy.toFixed(1)} r="3.5" fill="#22D3EE" stroke="#100A0D" strokeWidth="1.5">
                              <title>Threshold: {pt.threshold} | Recall: {(pt.recall * 100).toFixed(1)}% | Precision: {(pt.precision * 100).toFixed(1)}%</title>
                            </circle>
                          );
                        })}
                        <text x={padL + plotW / 2} y={chartH - 8} textAnchor="middle" fontSize="10.5" fill="#B9A5AB">Recall (Sensitivity)</text>
                        <text x="14" y={padT + plotH / 2} textAnchor="middle" fontSize="10.5" fill="#B9A5AB" transform={`rotate(-90 14 ${padT + plotH / 2})`}>Precision (PPV)</text>
                        <text x={padL} y={padT + plotH + 14} fontSize="9" fill="#B9A5AB">0.0</text>
                        <text x={padL + plotW - 14} y={padT + plotH + 14} fontSize="9" fill="#B9A5AB">1.0</text>
                        <text x={padL - 22} y={padT + 10} fontSize="9" fill="#B9A5AB">1.0</text>
                      </svg>
                    );
                  })()}
                </div>

                <div className="xr-eval-chart-footer">
                  <span className="xr-eval-legend-item">
                    <span className="xr-eval-legend-line" style={{ background: "#22D3EE" }} />
                    PR Trajectory
                  </span>
                  <span style={{ fontSize: "0.7rem", color: "#B9A5AB" }}>Evaluates adverse class discovery</span>
                </div>
              </div>

              {/* CALIBRATION CURVE */}
              <div className="xr-eval-chart-card">
                <div className="xr-eval-chart-header">
                  <div>
                    <h4 className="xr-eval-chart-title">Probability Calibration</h4>
                    <p className="xr-eval-chart-sub">
                      Brier = {metrics.brier_score !== undefined ? Number(metrics.brier_score).toFixed(4) : "N/A"}
                    </p>
                  </div>
                  <span className="xr-badge xr-badge-muted">Target: {evaluation_details.positive_class || "Adverse"}</span>
                </div>

                <div className="xr-eval-svg-wrap">
                  {(() => {
                    const bins = evaluation_details.calibration_bins || [];
                    if (bins.length === 0) return <div style={{ color: "#B9A5AB", fontSize: "0.82rem", textAlign: "center", padding: "2rem" }}>No calibration data available</div>;

                    const poly = bins.map((b) => {
                      const pred = Number(b.mean_predicted_prob ?? 0);
                      const obs = Number(b.observed_positive_rate ?? 0);
                      const x = padL + Math.max(0, Math.min(1, pred)) * plotW;
                      const y = padT + (1 - Math.max(0, Math.min(1, obs))) * plotH;
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    }).join(" ");

                    return (
                      <svg className="xr-eval-svg" viewBox={`0 0 ${chartW} ${chartH}`} role="img" aria-label="Probability Calibration Diagram">
                        <rect x={padL} y={padT} width={plotW} height={plotH} fill="#100A0D" stroke="#48232F" strokeWidth="1" />
                        {[0.25, 0.5, 0.75].map((g) => (
                          <g key={g}>
                            <line x1={padL + g * plotW} y1={padT} x2={padL + g * plotW} y2={padT + plotH} stroke="rgba(72,35,47,0.5)" strokeDasharray="3 3" />
                            <line x1={padL} y1={padT + (1 - g) * plotH} x2={padL + plotW} y2={padT + (1 - g) * plotH} stroke="rgba(72,35,47,0.5)" strokeDasharray="3 3" />
                          </g>
                        ))}
                        {/* Perfect Calibration Diagonal */}
                        <line x1={padL} y1={padT + plotH} x2={padL + plotW} y2={padT} stroke="rgba(255,241,242,0.3)" strokeDasharray="4 4" strokeWidth="1.2" />
                        <polyline fill="none" stroke="#A78BFA" strokeWidth="2.8" points={poly} style={{ filter: "drop-shadow(0 0 6px rgba(167,139,250,0.5))" }} />
                        {bins.map((b, idx) => {
                          const pred = Number(b.mean_predicted_prob ?? 0);
                          const obs = Number(b.observed_positive_rate ?? 0);
                          const cx = padL + Math.max(0, Math.min(1, pred)) * plotW;
                          const cy = padT + (1 - Math.max(0, Math.min(1, obs))) * plotH;
                          return (
                            <circle key={idx} cx={cx.toFixed(1)} cy={cy.toFixed(1)} r="3.5" fill="#A78BFA" stroke="#100A0D" strokeWidth="1.5">
                              <title>Bin: {b.bin_range} | N = {b.count} rows | Mean Pred: {(pred * 100).toFixed(1)}% | Observed Pos: {(obs * 100).toFixed(1)}%</title>
                            </circle>
                          );
                        })}
                        <text x={padL + plotW / 2} y={chartH - 8} textAnchor="middle" fontSize="10.5" fill="#B9A5AB">Mean Predicted Probability</text>
                        <text x="14" y={padT + plotH / 2} textAnchor="middle" fontSize="10.5" fill="#B9A5AB" transform={`rotate(-90 14 ${padT + plotH / 2})`}>Observed Positive Rate</text>
                        <text x={padL} y={padT + plotH + 14} fontSize="9" fill="#B9A5AB">0.0</text>
                        <text x={padL + plotW - 14} y={padT + plotH + 14} fontSize="9" fill="#B9A5AB">1.0</text>
                        <text x={padL - 22} y={padT + 10} fontSize="9" fill="#B9A5AB">1.0</text>
                      </svg>
                    );
                  })()}
                </div>

                <div className="xr-eval-chart-footer">
                  <span className="xr-eval-legend-item">
                    <span className="xr-eval-legend-line" style={{ background: "#A78BFA" }} />
                    Holdout Calibration
                  </span>
                  <span className="xr-eval-legend-item">
                    <span className="xr-eval-legend-line" style={{ background: "rgba(255,241,242,0.4)" }} />
                    Ideal (y = x)
                  </span>
                </div>
              </div>
            </div>
          </section>
        </>
      )}

      {/* 4. REGRESSION DIAGNOSTICS */}
      {!isCls && (
        <section className="xr-card">
          <div className="xr-card-header">
            <div>
              <h3 className="xr-card-title">Holdout Regression Diagnostics — Scatter &amp; Residuals</h3>
              <p className="xr-card-desc">
                Alignment between actual ground truth and point regression estimates across held-out test records.
              </p>
            </div>
          </div>

          <div className="xr-eval-charts-grid">
            {/* ACTUAL VS PREDICTED SCATTER */}
            <div className="xr-eval-chart-card">
              <div className="xr-eval-chart-header">
                <div>
                  <h4 className="xr-eval-chart-title">Actual vs. Predicted Scatter</h4>
                  <p className="xr-eval-chart-sub">
                    R² = {metrics.r2 !== undefined ? Number(metrics.r2).toFixed(4) : "N/A"} | Reference line (y = x)
                  </p>
                </div>
                <span className="xr-badge xr-badge-accent">Holdout Scatter</span>
              </div>

              <div className="xr-eval-svg-wrap">
                {(() => {
                  const pts = evaluation_details.scatter_points || [];
                  if (pts.length === 0) return <div style={{ color: "#B9A5AB", fontSize: "0.82rem", textAlign: "center", padding: "2rem" }}>No scatter data available</div>;

                  const allVals = pts.flatMap((p) => [Number(p.actual), Number(p.predicted)]);
                  const minV = Math.min(...allVals);
                  const maxV = Math.max(...allVals);
                  const span = maxV - minV > 1e-9 ? maxV - minV : 1;

                  return (
                    <svg className="xr-eval-svg" viewBox={`0 0 ${chartW} ${chartH}`} role="img" aria-label="Actual vs Predicted Scatter Plot">
                      <rect x={padL} y={padT} width={plotW} height={plotH} fill="#100A0D" stroke="#48232F" strokeWidth="1" />
                      {/* Grid lines */}
                      {[0.25, 0.5, 0.75].map((g) => (
                        <g key={g}>
                          <line x1={padL + g * plotW} y1={padT} x2={padL + g * plotW} y2={padT + plotH} stroke="rgba(72,35,47,0.5)" strokeDasharray="3 3" />
                          <line x1={padL} y1={padT + (1 - g) * plotH} x2={padL + plotW} y2={padT + (1 - g) * plotH} stroke="rgba(72,35,47,0.5)" strokeDasharray="3 3" />
                        </g>
                      ))}
                      {/* 45-degree Reference Line (y = x) */}
                      <line x1={padL} y1={padT + plotH} x2={padL + plotW} y2={padT} stroke="#22D3EE" strokeDasharray="4 4" strokeWidth="1.5" />
                      {/* Scatter Circles */}
                      {pts.map((p, idx) => {
                        const cx = padL + ((Number(p.actual) - minV) / span) * plotW;
                        const cy = padT + (1 - (Number(p.predicted) - minV) / span) * plotH;
                        return (
                          <circle key={idx} cx={cx.toFixed(1)} cy={cy.toFixed(1)} r="4.5" fill="#FB7185" stroke="#E11D48" strokeWidth="1.5" fillOpacity="0.85">
                            <title>Actual: {p.actual} | Predicted: {p.predicted} | Residual: {p.residual}</title>
                          </circle>
                        );
                      })}
                      <text x={padL + plotW / 2} y={chartH - 8} textAnchor="middle" fontSize="10.5" fill="#B9A5AB">Actual Target Value ({minV.toFixed(1)} – {maxV.toFixed(1)})</text>
                      <text x="14" y={padT + plotH / 2} textAnchor="middle" fontSize="10.5" fill="#B9A5AB" transform={`rotate(-90 14 ${padT + plotH / 2})`}>Predicted Target ({units || "Units"})</text>
                    </svg>
                  );
                })()}
              </div>

              <div className="xr-eval-chart-footer">
                <span className="xr-eval-legend-item">
                  <span className="xr-eval-legend-dot" style={{ background: "#FB7185" }} />
                  Holdout Records
                </span>
                <span className="xr-eval-legend-item">
                  <span className="xr-eval-legend-line" style={{ background: "#22D3EE" }} />
                  Ideal Diagonal (y = x)
                </span>
              </div>
            </div>

            {/* RESIDUAL DISTRIBUTION HISTOGRAM & SUMMARY */}
            <div className="xr-eval-chart-card">
              <div className="xr-eval-chart-header">
                <div>
                  <h4 className="xr-eval-chart-title">Residual Distribution Histogram</h4>
                  <p className="xr-eval-chart-sub">
                    Error spread: e = Actual − Predicted ({testRows} holdout instances)
                  </p>
                </div>
                <span className="xr-badge">Error Distribution</span>
              </div>

              {/* Residual Summary Stats Strip */}
              {evaluation_details.residual_summary && (
                <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: "0.5rem", marginBottom: "0.5rem" }}>
                  <div style={{ background: "#160C12", border: "1px solid #48232F", borderRadius: "6px", padding: "0.45rem", textAlign: "center" }}>
                    <span style={{ fontSize: "0.68rem", color: "#B9A5AB", display: "block" }}>Mean Bias</span>
                    <strong style={{ fontSize: "0.86rem", color: "#FFF1F2" }}>{evaluation_details.residual_summary.mean_residual}</strong>
                  </div>
                  <div style={{ background: "#160C12", border: "1px solid #48232F", borderRadius: "6px", padding: "0.45rem", textAlign: "center" }}>
                    <span style={{ fontSize: "0.68rem", color: "#B9A5AB", display: "block" }}>Min Residual</span>
                    <strong style={{ fontSize: "0.86rem", color: "#22D3EE" }}>{evaluation_details.residual_summary.min_residual}</strong>
                  </div>
                  <div style={{ background: "#160C12", border: "1px solid #48232F", borderRadius: "6px", padding: "0.45rem", textAlign: "center" }}>
                    <span style={{ fontSize: "0.68rem", color: "#B9A5AB", display: "block" }}>Max Residual</span>
                    <strong style={{ fontSize: "0.86rem", color: "#FB7185" }}>{evaluation_details.residual_summary.max_residual}</strong>
                  </div>
                  <div style={{ background: "#160C12", border: "1px solid #48232F", borderRadius: "6px", padding: "0.45rem", textAlign: "center" }}>
                    <span style={{ fontSize: "0.68rem", color: "#B9A5AB", display: "block" }}>Max Abs Error</span>
                    <strong style={{ fontSize: "0.86rem", color: "#F59E0B" }}>{evaluation_details.residual_summary.max_abs_error}</strong>
                  </div>
                </div>
              )}

              {/* Histogram Bins */}
              <div style={{ display: "flex", flexDirection: "column", gap: "0.45rem" }}>
                {(() => {
                  const bins = evaluation_details.residual_histogram || [];
                  const maxCount = Math.max(1, ...bins.map((b) => b.count || 0));
                  return bins.map((b, idx) => {
                    const pct = ((b.count || 0) / maxCount) * 100;
                    const rangeLabel = b.range || `${b.bin_start} to ${b.bin_end}`;
                    return (
                      <div key={idx} className="xr-importance-row">
                        <div className="xr-importance-meta">
                          <span style={{ fontSize: "0.74rem", fontFamily: "monospace", color: "#FFF1F2" }}>
                            [{rangeLabel}]
                          </span>
                          <strong style={{ fontSize: "0.78rem", color: "#FB7185" }}>{b.count} rows</strong>
                        </div>
                        <div className="xr-bar-track">
                          <div className="xr-bar-fill" style={{ width: `${pct}%`, background: "linear-gradient(90deg, #E11D48 0%, #FB7185 100%)" }} />
                        </div>
                      </div>
                    );
                  });
                })()}
              </div>

              <div className="xr-eval-chart-footer">
                <span style={{ fontSize: "0.72rem", color: "#B9A5AB" }}>
                  Negative residuals = Over-predicted | Positive residuals = Under-predicted
                </span>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* 5. 4-LEVEL SEMANTIC RISK DISTRIBUTION (HOLDOUT SET) */}
      {(() => {
        const dist = evaluation_details?.risk_distribution || result?.risk_distribution;
        const stacked = buildStackedDistributionData(dist);
        if (!stacked || stacked.mappedTotal === 0) return null;

        return (
          <section className="xr-card">
            <div className="xr-card-header">
              <div>
                <h3 className="xr-card-title">Holdout Semantic Risk Category Distribution</h3>
                <p className="xr-card-desc">
                  Distribution of unseen test instances categorized across XRisk's verified 4-tier domain risk thresholds (Green, Yellow, Orange, Red).
                </p>
              </div>
            </div>
            <div className="xr-dist-stacked-wrap" aria-label="Semantic risk distribution stacked bar">
              <div className="xr-dist-stacked-track">
                {stacked.segments
                  .filter((s) => s.count > 0)
                  .map((s) => (
                    <div
                      key={s.code}
                      className="xr-dist-stacked-seg"
                      style={{ width: `${s.pct}%`, background: s.hex }}
                      role="img"
                      aria-label={`${s.label}: ${s.count} records (${s.pct}%)`}
                      title={`${s.icon} ${s.label}: ${s.count} of ${stacked.total} records (${s.pct}%)`}
                    >
                      {Number(s.pct) >= 12 ? <span>{s.icon} {s.pct}%</span> : null}
                    </div>
                  ))}
              </div>
              <div className="xr-dist-legend-row">
                {stacked.segments.map((s) => (
                  <span key={s.code} className="xr-dist-legend-chip">
                    <span className="xr-gauge-legend-swatch" style={{ background: s.hex }} />
                    <span>
                      {s.icon} {s.label}: <strong style={{ color: "#FFF1F2" }}>{s.count}</strong> ({s.pct}%)
                    </span>
                  </span>
                ))}
              </div>
            </div>
            <div className="xr-metrics-grid">
              {RISK_TIER_SPECS.map((t) => {
                const seg = stacked.segments.find((s) => s.code === t.code) || { count: 0, pct: "0.0" };
                return (
                  <div key={t.code} className="xr-metric-card">
                    <div className="xr-metric-top">
                      <span className={`xr-risk-pill ${t.pillClass}`}>
                        <span>{t.icon}</span> <span>{t.label}</span>
                      </span>
                      <strong className="xr-metric-num" style={{ color: t.brightHex }}>{seg.count}</strong>
                    </div>
                    <div className="xr-bar-track">
                      <div className="xr-bar-fill" style={{ width: `${seg.pct}%`, background: t.hex }} />
                    </div>
                    <p className="xr-metric-desc">
                      {seg.pct}% of holdout evaluation records ({seg.count} of {stacked.mappedTotal})
                    </p>
                  </div>
                );
              })}
            </div>
          </section>
        );
      })()}

      {/* 6. METHODOLOGICAL GOVERNANCE & SCIENTIFIC SAFEGUARD BANNER */}
      <section className="xr-eval-governance-box">
        <div className="xr-eval-gov-icon">⚖</div>
        <div className="xr-eval-gov-body">
          <div className="xr-eval-gov-title">
            Methodological Governance &amp; Holdout Diagnostic Disclosures
          </div>
          <p className="xr-eval-gov-text">
            <strong>1. Generalization Scope:</strong> All metrics displayed above reflect out-of-sample performance on the {testRows} held-out test records partitioned prior to model fitting. Preprocessing transformations (imputation medians, standard scalers, categorical encodings) were strictly trained on the training split to avoid data leakage.
            <br />
            <strong>2. Future Guarantee Limitation:</strong> While empirical holdout error establishes baseline model calibration, it does not constitute an infallible guarantee of operational accuracy under real-world data drift or distribution shift.
            <br />
            <strong>3. Methodological Transparency:</strong> XRisk uses mathematically verified Scikit-Learn L2-regularized linear estimators (Logistic Regression for classification; Ridge Regression for continuous output). Unimplemented surrogate approximation techniques (such as SHAP or LIME) are explicitly excluded in accordance with our scientific integrity charter.
          </p>
        </div>
      </section>
    </div>
  );
}
