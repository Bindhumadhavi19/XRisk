import React from "react";

const PAGE_METADATA = {
  dashboard: {
    title: "Executive Overview & System Dashboard",
    subtitle:
      "Predict. Understand. Decide with Confidence — Multi-sector explainable risk analytics.",
  },
  workspace: {
    title: "Predict Risk — Interactive ML Workspace",
    subtitle:
      "Step 1: Select Data Source → Step 2: Configure Target & Split → Step 3: Train & Get Prediction.",
  },
  library: {
    title: "Multi-Sector Built-In Dataset Library",
    subtitle:
      "Curated benchmark CSV datasets across Healthcare, Finance, Education, Cybersecurity, Environment, and Manufacturing.",
  },
  insights: {
    title: "Why This Prediction? — Explainability & Insights",
    subtitle:
      "Model feature attribution (Linear coefficients / Tree impurity, SHAP, LIME) and holdout test evaluation.",
  },
  benchmark: {
    title: "Fair Multi-Model Benchmarking Studio",
    subtitle:
      "Compare L2 Logistic / Ridge baselines against Random Forest & Gradient Boosting on identical frozen splits and K-Fold CV.",
  },
  history: {
    title: "Prediction History",
    subtitle:
      "Audit trail of real prediction runs executed during your session.",
  },
  about: {
    title: "About XRisk Framework",
    subtitle:
      "System architecture, leakage-free ML methodology, SSRF safeguards, and academic project documentation.",
  },
};

export function SidebarNav({
  activeView,
  onSelectView,
  libraryCount = 6,
  historyCount = 0,
  hasActiveResult = false,
  healthStatus,
  healthError,
}) {
  const isOnline = healthStatus && healthStatus.status === "ok";
  const dbUp = healthStatus?.database?.reachable;

  const navItems = [
    { id: "dashboard", label: "Dashboard", icon: "◈" },
    { id: "workspace", label: "Predict Risk", icon: "⚡" },
    { id: "library", label: "Dataset Library", icon: "▤", badge: libraryCount },
    {
      id: "insights",
      label: "Insights",
      icon: "✦",
      badge: hasActiveResult ? "Ready" : null,
    },
    { id: "benchmark", label: "Benchmark", icon: "⇄" },
    {
      id: "history",
      label: "History",
      icon: "◷",
      badge: historyCount > 0 ? historyCount : null,
    },
    { id: "about", label: "About", icon: "ⓘ" },
  ];

  return (
    <aside className="xr-sidebar" aria-label="Main application navigation">
      <div className="xr-sidebar-top">
        <div className="xr-brand">
          <div className="xr-logo-badge">XR</div>
          <div className="xr-brand-text">
            <span className="xr-brand-name">XRisk</span>
            <span className="xr-brand-tag">Explainable ML Framework</span>
          </div>
        </div>

        <div>
          <div className="xr-sidebar-section-label">Analytics Platform</div>
          <nav className="xr-sidebar-nav">
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                className={`xr-side-link ${
                  activeView === item.id ? "xr-side-link-active" : ""
                }`}
                onClick={() => onSelectView(item.id)}
              >
                <span className="xr-side-link-left">
                  <span className="xr-side-icon" aria-hidden="true">
                    {item.icon}
                  </span>
                  <span>{item.label}</span>
                </span>
                {item.badge !== null && item.badge !== undefined && (
                  <span className="xr-side-count">{item.badge}</span>
                )}
              </button>
            ))}
          </nav>
        </div>
      </div>

      <div className="xr-sidebar-footer">
        <div className="xr-sidebar-status-box">
          <div className="xr-status-row">
            <span>Flask ML API</span>
            <strong style={{ color: isOnline ? "#4ade80" : "#f87171" }}>
              {isOnline ? "Online" : healthError ? "Offline" : "Checking"}
            </strong>
          </div>
          <div className="xr-status-row">
            <span>MongoDB Store</span>
            <strong style={{ color: dbUp ? "#4ade80" : "#fbbf24" }}>
              {dbUp ? "Reachable" : "Standby"}
            </strong>
          </div>
          <div className="xr-status-row">
            <span>Leakage Guard</span>
            <strong style={{ color: "#60a5fa" }}>Train-Only Fit</strong>
          </div>
        </div>
        <span>XRisk v1.0 • Final-Year Project</span>
      </div>
    </aside>
  );
}

export function HeaderBar({
  activeView,
  healthStatus,
  healthError,
  onRefreshHealth,
}) {
  const isOnline = healthStatus && healthStatus.status === "ok";
  const dbUp = healthStatus?.database?.reachable;
  const pageMeta = PAGE_METADATA[activeView] || PAGE_METADATA.dashboard;

  return (
    <header className="xr-topbar">
      <div className="xr-topbar-left">
        <h1 className="xr-page-title">{pageMeta.title}</h1>
        <p className="xr-page-subtitle">{pageMeta.subtitle}</p>
      </div>

      <div className="xr-status-cluster">
        <span
          className={`xr-pill ${
            isOnline ? "xr-pill-ok" : healthError ? "xr-pill-err" : "xr-pill-warn"
          }`}
        >
          <span className="xr-dot" />
          API: {isOnline ? "Connected" : healthError ? "Offline" : "Checking..."}
        </span>
        {healthStatus && (
          <span className={`xr-pill ${dbUp ? "xr-pill-ok" : "xr-pill-err"}`}>
            MongoDB: {dbUp ? "Reachable" : "Unavailable"}
          </span>
        )}
        <button
          type="button"
          className="xr-btn-ghost"
          onClick={onRefreshHealth}
          title="Re-check backend health"
        >
          Check API
        </button>
      </div>
    </header>
  );
}
