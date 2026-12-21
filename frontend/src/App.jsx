import React, { useEffect, useState, useCallback } from "react";
import {
  clearAuthToken,
  fetchBackendHealth,
  fetchCurrentUser,
  fetchDatasetById,
  fetchDatasetLibrary,
  getApiBaseUrl,
  getAuthToken,
  loginAccount,
  logoutAccount,
  previewCsvFromUrl,
  registerAccount,
  runModelBenchmarkRequest,
  runPredictionRequest,
} from "./api/xriskApi";
import { extractCsvMetadata } from "./utils/csvParser";
import { formatIndianNumber, formatIndianTime12Hour } from "./utils/localeFormatters";
import { HeaderBar, SidebarNav } from "./components/HeaderBar";
import { DatasetUploader } from "./components/DatasetUploader";
import { DatasetLibrary } from "./components/DatasetLibrary";
import { ResultsSummary } from "./components/ResultsSummary";
import { ExplainabilityPanel } from "./components/ExplainabilityPanel";
import { PredictionsTable } from "./components/PredictionsTable";

const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
const UI_PREFS_STORAGE_KEY = "xrisk_ui_prefs_v1";

const MODEL_CATALOG_BY_TASK = {
  classification: [
    { id: "logistic_regression", label: "L2 Logistic Regression (Default Baseline)", family: "linear" },
    { id: "random_forest", label: "Random Forest Classifier", family: "tree" },
    { id: "gradient_boosting", label: "Gradient Boosting Classifier", family: "tree" },
  ],
  regression: [
    { id: "ridge_regression", label: "Ridge Regression (Default Baseline)", family: "linear" },
    { id: "random_forest", label: "Random Forest Regressor", family: "tree" },
    { id: "gradient_boosting", label: "Gradient Boosting Regressor", family: "tree" },
  ],
};

function scrubSensitiveLocalStorage() {
  try {
    window.localStorage.removeItem("xrisk_run_history_v1");
    window.localStorage.removeItem("xrisk_prediction_history_v2");
  } catch {
    // Ignore
  }
}

function loadUiPrefs() {
  scrubSensitiveLocalStorage();
  try {
    const raw = window.localStorage.getItem(UI_PREFS_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

export default function App() {
  const [activeView, setActiveView] = useState("dashboard");
  const [sourceMode, setSourceMode] = useState("upload");

  const [healthStatus, setHealthStatus] = useState(null);
  const [healthError, setHealthError] = useState(null);

  const [libraryDatasets, setLibraryDatasets] = useState([]);
  const [isLoadingLibrary, setIsLoadingLibrary] = useState(false);
  const [selectedLibraryDataset, setSelectedLibraryDataset] = useState(null);

  const [file, setFile] = useState(null);
  const [csvUrl, setCsvUrl] = useState("");
  const [isFetchingUrl, setIsFetchingUrl] = useState(false);
  const [csvMeta, setCsvMeta] = useState(null);

  const [targetColumn, setTargetColumn] = useState("");
  const [taskType, setTaskType] = useState("auto");
  const [selectedModelType, setSelectedModelType] = useState(null);
  const [testSize, setTestSize] = useState(0.2);
  const [maxPredictions, setMaxPredictions] = useState(25);

  const [isSubmitting, setIsSubmitting] = useState(false);
  const [uiError, setUiError] = useState(null);
  const [result, setResult] = useState(null);
  const [authUser, setAuthUser] = useState(null);
  const [authChecking, setAuthChecking] = useState(Boolean(getAuthToken()));
  const [authMode, setAuthMode] = useState("login");
  const [authName, setAuthName] = useState("");
  const [authEmail, setAuthEmail] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [authError, setAuthError] = useState("");
  const [authSubmitting, setAuthSubmitting] = useState(false);
  const [runHistory, setRunHistory] = useState([]);

  const [benchmarkResult, setBenchmarkResult] = useState(null);
  const [isBenchmarking, setIsBenchmarking] = useState(false);
  const [benchmarkError, setBenchmarkError] = useState(null);
  const [benchmarkCvFolds, setBenchmarkCvFolds] = useState(5);
  const [benchmarkRandomSeed, setBenchmarkRandomSeed] = useState(42);
  const [benchmarkMetricKey, setBenchmarkMetricKey] = useState("f1_macro");

  const resolveEffectiveTaskType = useCallback(() => {
    if (taskType === "classification" || taskType === "regression") {
      return taskType;
    }
    if (selectedLibraryDataset?.task_type === "classification" || selectedLibraryDataset?.task_type === "regression") {
      return selectedLibraryDataset.task_type;
    }
    if (csvMeta?.previewRows?.length && targetColumn) {
      const vals = csvMeta.previewRows
        .map((r) => r?.[targetColumn])
        .filter((v) => v !== null && v !== undefined && String(v).trim() !== "");
      if (vals.length > 0 && vals.some((v) => Number.isNaN(Number(v)))) {
        return "classification";
      }
      const uniqueCount = new Set(vals.map((v) => String(v))).size;
      if (uniqueCount > 0 && uniqueCount <= 2) return "classification";
      return "regression";
    }
    return "classification";
  }, [taskType, selectedLibraryDataset, csvMeta, targetColumn]);

  const availableModels = MODEL_CATALOG_BY_TASK[resolveEffectiveTaskType()] || MODEL_CATALOG_BY_TASK.classification;

  const saveHistoryEntry = useCallback((entry) => {
    // Strictly in-memory per authenticated session; sensitive inputs never written to localStorage
    setRunHistory((prev) => [entry, ...prev].slice(0, 25));
  }, []);

  const clearHistory = () => {
    setRunHistory([]);
  };

  const checkHealth = useCallback(async () => {
    try {
      setHealthError(null);
      const data = await fetchBackendHealth();
      setHealthStatus(data);
    } catch (err) {
      setHealthStatus(null);
      setHealthError(err.message || "Backend health check failed.");
    }
  }, []);

  const loadLibraryCatalog = useCallback(async () => {
    try {
      setIsLoadingLibrary(true);
      const data = await fetchDatasetLibrary();
      setLibraryDatasets(data.datasets || []);
    } catch {
      // Non-blocking on initial render
    } finally {
      setIsLoadingLibrary(false);
    }
  }, []);

  useEffect(() => {
    scrubSensitiveLocalStorage();
    loadUiPrefs();
    checkHealth();
    const token = getAuthToken();
    if (token) {
      fetchCurrentUser()
        .then((res) => {
          if (res?.user) {
            setAuthUser(res.user);
            loadLibraryCatalog();
          }
        })
        .catch(() => {
          clearAuthToken();
          setAuthUser(null);
        })
        .finally(() => setAuthChecking(false));
    } else {
      setAuthChecking(false);
    }
    const onUnauth = () => {
      setAuthUser(null);
      setRunHistory([]);
      setResult(null);
      setSelectedModelType(null);
      setBenchmarkResult(null);
      setBenchmarkError(null);
    };
    window.addEventListener("xrisk:unauthorized", onUnauth);
    return () => window.removeEventListener("xrisk:unauthorized", onUnauth);
  }, [checkHealth, loadLibraryCatalog]);

  const handleAuthSubmit = async (event) => {
    event.preventDefault();
    setAuthError("");
    setAuthSubmitting(true);
    try {
      const response = authMode === "register"
        ? await registerAccount({ name: authName.trim(), email: authEmail.trim(), password: authPassword })
        : await loginAccount({ email: authEmail.trim(), password: authPassword });
      if (!response?.user) throw new Error("Authentication succeeded, but the user profile was not returned.");
      setAuthUser(response.user);
      setAuthPassword("");
      setActiveView("dashboard");
      loadLibraryCatalog();
    } catch (error) {
      setAuthError(error.message || "Unable to authenticate. Please try again.");
    } finally {
      setAuthSubmitting(false);
    }
  };

  const handleSignOut = async () => {
    await logoutAccount();
    clearAuthToken();
    setAuthUser(null);
    setRunHistory([]);
    setResult(null);
    setLibraryDatasets([]);
    setSelectedLibraryDataset(null);
    setActiveView("dashboard");
    setAuthMode("login");
    setAuthPassword("");
    setAuthError("");
  };

  const recordRunInHistory = (apiResponse, label, sectorLabel) => {
    const primaryMetric =
      apiResponse.task_type === "classification"
        ? `Accuracy: ${((apiResponse.metrics?.accuracy || 0) * 100).toFixed(1)}% | F1: ${(
            (apiResponse.metrics?.f1_macro || 0) * 100
          ).toFixed(1)}%`
        : `R²: ${Number(apiResponse.metrics?.r2 || 0).toFixed(4)} | RMSE: ${Number(
            apiResponse.metrics?.rmse || 0
          ).toFixed(4)}`;

    saveHistoryEntry({
      id: `run-${Date.now()}`,
      timestamp: formatIndianTime12Hour(new Date()),
      datasetName: label,
      sector: sectorLabel,
      targetColumn: apiResponse.target_column,
      taskType: apiResponse.task_type,
      modelName: apiResponse.model?.name || "baseline",
      primaryMetric,
      result: apiResponse,
    });
  };

  const handleFileChange = (selectedFile) => {
    setUiError(null);
    setResult(null);

    if (!selectedFile.name.toLowerCase().endsWith(".csv")) {
      setFile(null);
      setCsvMeta(null);
      setTargetColumn("");
      setUiError({
        title: "Invalid File Format",
        message: "Please select a valid '.csv' file.",
      });
      return;
    }
    if (selectedFile.size > MAX_UPLOAD_BYTES) {
      setFile(null);
      setCsvMeta(null);
      setTargetColumn("");
      setUiError({
        title: "File Too Large",
        message: "Selected CSV file exceeds the 25 MB maximum upload limit.",
      });
      return;
    }

    const reader = new FileReader();
    reader.onload = (event) => {
      try {
        const text = String(event.target?.result || "");
        const meta = extractCsvMetadata(text);
        if (meta.rowCount < 10) {
          throw new Error(
            `Dataset has only ${meta.rowCount} data row(s). At least 10 valid rows are required.`
          );
        }
        setSourceMode("upload");
        setSelectedLibraryDataset(null);
        setFile(selectedFile);
        setCsvMeta(meta);
        setTargetColumn(meta.headers[meta.headers.length - 1] || "");
      } catch (parseErr) {
        setFile(null);
        setCsvMeta(null);
        setTargetColumn("");
        setUiError({
          title: "CSV Validation Error",
          message: parseErr.message || "Unable to read CSV headers.",
        });
      }
    };
    reader.onerror = () => {
      setUiError({
        title: "File Read Error",
        message: "Failed to read the selected file from disk.",
      });
    };
    reader.readAsText(selectedFile);
  };

  const handleFetchUrlPreview = async () => {
    setUiError(null);
    setResult(null);

    if (!csvUrl.trim()) {
      setUiError({
        title: "Missing CSV URL",
        message: "Enter a public HTTP/HTTPS URL pointing to a raw CSV file.",
      });
      return;
    }

    setIsFetchingUrl(true);
    try {
      const preview = await previewCsvFromUrl(csvUrl.trim());
      setSourceMode("url");
      setFile(null);
      setSelectedLibraryDataset(null);
      setCsvMeta({
        headers: preview.headers,
        rowCount: preview.row_count,
        previewRows: preview.preview_rows,
        filename: preview.filename,
        sourceUrl: preview.url,
      });
      setTargetColumn(
        preview.suggested_target ||
          preview.headers[preview.headers.length - 1] ||
          ""
      );
    } catch (err) {
      setCsvMeta(null);
      setTargetColumn("");
      setUiError({
        title: err.code ? `URL Import Error (${err.code})` : "URL Import Error",
        message: err.message,
        details: err.details || null,
      });
    } finally {
      setIsFetchingUrl(false);
    }
  };

  const handleUseLibraryDataset = async (datasetId) => {
    setUiError(null);
    setResult(null);
    try {
      const details = await fetchDatasetById(datasetId);
      setSourceMode("library");
      setFile(null);
      setCsvUrl("");
      setSelectedLibraryDataset(details);
      setCsvMeta({
        headers: details.headers,
        rowCount: details.row_count,
        previewRows: details.preview_rows,
        filename: details.filename,
      });
      setTargetColumn(details.target_column);
      setTaskType(details.task_type || "auto");
      setActiveView("workspace");
    } catch (err) {
      setUiError({
        title: "Dataset Library Error",
        message: err.message,
        details: err.details || null,
      });
    }
  };

  const handleRunLibraryDatasetNow = async (ds) => {
    await handleUseLibraryDataset(ds.id);
    setIsSubmitting(true);
    try {
      const data = await runPredictionRequest({
        datasetId: ds.id,
        targetColumn: ds.target_column,
        taskType: ds.task_type || "auto",
        testSize,
        maxPredictions,
      });
      setResult(data);
      recordRunInHistory(data, ds.name, ds.sector);
    } catch (err) {
      setResult(null);
      setUiError({
        title: err.code ? `Error (${err.code})` : "Prediction Error",
        message: err.message,
        details: err.details || null,
      });
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleReset = () => {
    setFile(null);
    setCsvUrl("");
    setSelectedLibraryDataset(null);
    setCsvMeta(null);
    setTargetColumn("");
    setTaskType("auto");
    setSelectedModelType(null);
    setTestSize(0.2);
    setMaxPredictions(25);
    setUiError(null);
    setResult(null);
    setBenchmarkResult(null);
    setBenchmarkError(null);
  };

  const handleRunBenchmark = async (datasetOverride = null) => {
    if (isBenchmarking) return;
    setBenchmarkError(null);
    setIsBenchmarking(true);
    try {
      const targetDs = datasetOverride || selectedLibraryDataset;
      const data = await runModelBenchmarkRequest({
        file: sourceMode === "upload" ? file : null,
        csvUrl: sourceMode === "url" ? csvUrl.trim() : "",
        datasetId: targetDs?.id || "",
        targetColumn: targetColumn || targetDs?.target_column || "",
        taskType: taskType || targetDs?.task_type || "auto",
        testSize,
        randomSeed: Number(benchmarkRandomSeed) || 42,
        cvFolds: Number(benchmarkCvFolds) || 5,
        enableCv: true,
      });
      setBenchmarkResult(data);
      setBenchmarkMetricKey(data.task_type === "regression" ? "r2" : "f1_macro");
    } catch (err) {
      setBenchmarkError({
        title: err.code ? `Benchmark Error (${err.code})` : "Benchmark Failed",
        message: err.message,
        details: err.details || null,
      });
    } finally {
      setIsBenchmarking(false);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setUiError(null);

    if (!targetColumn) {
      setUiError({
        title: "Missing Target Column",
        message: "Please select a target column to predict.",
      });
      return;
    }

    setIsSubmitting(true);
    try {
      const data = await runPredictionRequest({
        file: sourceMode === "upload" ? file : null,
        csvUrl: sourceMode === "url" ? csvUrl.trim() : "",
        datasetId:
          sourceMode === "library" && selectedLibraryDataset
            ? selectedLibraryDataset.id
            : "",
        targetColumn,
        taskType,
        modelType: selectedModelType || undefined,
        testSize,
        maxPredictions,
      });
      setResult(data);
      const label =
        sourceMode === "library" && selectedLibraryDataset
          ? selectedLibraryDataset.name
          : sourceMode === "upload" && file
          ? file.name
          : csvMeta?.filename || "Remote URL CSV";      const sectorLabel =
        sourceMode === "library" && selectedLibraryDataset
          ? selectedLibraryDataset.sector
          : sourceMode === "upload"
          ? "Custom Upload"
          : "Remote URL";
      recordRunInHistory(data, label, sectorLabel);
    } catch (err) {
      setResult(null);
      setUiError({
        title: err.code ? `Error (${err.code})` : "Prediction Error",
        message: err.message,
        details: err.details || null,
      });
    } finally {
      setIsSubmitting(false);
    }
  };

  const latestRun = runHistory[0] || null;

  if (authChecking) {
    return (
      <div style={{ minHeight: "100vh", display: "grid", placeItems: "center", background: "#100A0D", color: "#FFF1F2" }}>
        <div className="xr-auth-card" role="status">Checking your XRisk session...</div>
      </div>
    );
  }

  if (!authUser) {
    return (
      <div style={{ minHeight: "100vh", display: "grid", placeItems: "center", padding: "1.25rem", background: "#100A0D", color: "#FFF1F2" }}>
        <section className="xr-auth-card">
          <div style={{ textAlign: "center", marginBottom: "1.5rem" }}>
            <div className="xr-logo-badge" style={{ margin: "0 auto 0.8rem" }}>XR</div>
            <h1 style={{ margin: 0, color: "#FFF1F2" }}>Welcome to XRisk</h1>
            <p style={{ color: "#B9A5AB", fontSize: "0.85rem" }}>Sign in to access the Explainable ML Framework.</p>
          </div>
          <div className="xr-auth-tabs" role="tablist" aria-label="Account access">
            <button type="button" role="tab" aria-selected={authMode === "login"} className={`xr-auth-tab ${authMode === "login" ? "active" : ""}`} onClick={() => { setAuthMode("login"); setAuthError(""); }}>Sign In</button>
            <button type="button" role="tab" aria-selected={authMode === "register"} className={`xr-auth-tab ${authMode === "register" ? "active" : ""}`} onClick={() => { setAuthMode("register"); setAuthError(""); }}>Create Account</button>
          </div>
          {authError && <div className="xr-alert xr-alert-error" role="alert" style={{ marginBottom: "1rem" }}>{authError}</div>}
          <form onSubmit={handleAuthSubmit}>
            {authMode === "register" && (
              <div className="xr-auth-field">
                <label className="xr-auth-label" htmlFor="xr-auth-name">Full Name</label>
                <input id="xr-auth-name" className="xr-auth-input" type="text" autoComplete="name" value={authName} onChange={(event) => setAuthName(event.target.value)} maxLength={100} required />
              </div>
            )}
            <div className="xr-auth-field">
              <label className="xr-auth-label" htmlFor="xr-auth-email">Email Address</label>
              <input id="xr-auth-email" className="xr-auth-input" type="email" autoComplete="email" value={authEmail} onChange={(event) => setAuthEmail(event.target.value)} maxLength={254} required />
            </div>
            <div className="xr-auth-field">
              <label className="xr-auth-label" htmlFor="xr-auth-password">Password</label>
              <input id="xr-auth-password" className="xr-auth-input" type="password" autoComplete={authMode === "login" ? "current-password" : "new-password"} value={authPassword} onChange={(event) => setAuthPassword(event.target.value)} minLength={8} maxLength={128} required />
              {authMode === "register" && <p style={{ color: "#B9A5AB", fontSize: "0.72rem", margin: "0.35rem 0 0" }}>Use at least 8 characters, including a letter and a number.</p>}
            </div>
            <button type="submit" className="xr-btn-primary" style={{ width: "100%", justifyContent: "center" }} disabled={authSubmitting}>
              {authSubmitting ? "Please wait..." : authMode === "login" ? "Sign In to XRisk" : "Create XRisk Account"}
            </button>
          </form>
          <p style={{ color: "#8E757D", fontSize: "0.72rem", textAlign: "center", margin: "1.25rem 0 0" }}>Secure access powered by your XRisk account.</p>
        </section>
      </div>
    );
  }

  return (
    <div className="xr-app-layout">
      <SidebarNav
        activeView={activeView}
        onSelectView={setActiveView}
        libraryCount={libraryDatasets.length || 6}
        historyCount={runHistory.length}
        hasActiveResult={Boolean(result)}
        healthStatus={healthStatus}
        healthError={healthError}
      />

      <div className="xr-viewport">
        <HeaderBar
          activeView={activeView}
          healthStatus={healthStatus}
          healthError={healthError}
          onRefreshHealth={checkHealth}
        />
        <div style={{ display: "flex", justifyContent: "flex-end", alignItems: "center", gap: "0.75rem", padding: "0.5rem 1.5rem", background: "#180F14", borderBottom: "1px solid #48232F" }}>
          <span className="xr-user-pill">Signed in: {authUser.name || authUser.email}</span>
          <button type="button" className="xr-btn-ghost" onClick={handleSignOut}>Sign Out</button>
        </div>

        <main className="xr-main">
          {healthError && (
            <div className="xr-alert xr-alert-warn" role="alert">
              <div>
                <strong>Backend Connection Notice:</strong> {healthError} (Configured
                API Base URL: <code>{getApiBaseUrl()}</code>)
              </div>
              <button
                type="button"
                className="xr-btn-secondary"
                onClick={checkHealth}
              >
                Retry
              </button>
            </div>
          )}

          {uiError && (
            <div className="xr-alert xr-alert-error" role="alert">
              <div>
                <strong>{uiError.title}:</strong> {uiError.message}
                {uiError.details && (
                  <pre className="xr-error-details">
                    {JSON.stringify(uiError.details, null, 2)}
                  </pre>
                )}
              </div>
            </div>
          )}

          {activeView === "dashboard" && (
            <>
              <section className="xr-hero-banner">
                <div className="xr-hero-content">
                  <span className="xr-hero-eyebrow">
                    Multi-Sector Explainable Risk Intelligence
                  </span>
                  <h2 className="xr-hero-title">
                    An Explainable Machine Learning Framework for Reliable Risk Prediction
                  </h2>
                  <p className="xr-hero-desc">
                    Predict. Understand. Decide with Confidence. Upload custom CSV
                    datasets, import from public URLs, or launch built-in sector
                    benchmarks with leakage-free evaluation and transparent feature
                    attribution.
                  </p>
                  <div className="xr-feature-pills">
                    <span className="xr-feature-pill">✓ Accurate Holdout Evaluation</span>
                    <span className="xr-feature-pill">✓ Explainable AI Attribution</span>
                    <span className="xr-feature-pill">✓ Sector Independent (6 Domains)</span>
                    <span className="xr-feature-pill">✓ Leakage-Safe Train/Test Split</span>
                  </div>
                </div>
                <div className="xr-hero-actions">
                  <button
                    type="button"
                    className="xr-btn-light"
                    onClick={() => setActiveView("workspace")}
                  >
                    Start Prediction →
                  </button>
                  <button
                    type="button"
                    className="xr-btn-outline-light"
                    onClick={() => {
                      setSourceMode("upload");
                      setActiveView("workspace");
                    }}
                  >
                    Upload CSV
                  </button>
                  <button
                    type="button"
                    className="xr-btn-outline-light"
                    onClick={() => setActiveView("library")}
                  >
                    Open Dataset Library
                  </button>
                </div>
              </section>

              <section className="xr-kpi-grid" aria-label="Session metrics summary">
                <div className="xr-kpi-card">
                  <span className="xr-kpi-label">Predictions Run (Session)</span>
                  <strong className="xr-kpi-value">{runHistory.length}</strong>
                  <span className="xr-kpi-sub">
                    {runHistory.length > 0
                      ? `Latest: ${latestRun.datasetName}`
                      : "No runs executed yet in this session"}
                  </span>
                </div>
                <div className="xr-kpi-card">
                  <span className="xr-kpi-label">Built-In Industry Sectors</span>
                  <strong className="xr-kpi-value">
                    {libraryDatasets.length || 6} Sectors
                  </strong>
                  <span className="xr-kpi-sub">
                    Healthcare, Finance, Education, Cyber, Environment, Mfg
                  </span>
                </div>
                <div className="xr-kpi-card">
                  <span className="xr-kpi-label">Latest Model Evaluation</span>
                  <strong className="xr-kpi-value">
                    {latestRun ? latestRun.taskType.toUpperCase() : "Awaiting Run"}
                  </strong>
                  <span className="xr-kpi-sub">
                    {latestRun
                      ? latestRun.primaryMetric
                      : "Run a dataset to compute holdout metrics"}
                  </span>
                </div>
                <div className="xr-kpi-card">
                  <span className="xr-kpi-label">Ingestion Modes</span>
                  <strong className="xr-kpi-value">3 Sources</strong>
                  <span className="xr-kpi-sub">
                    Local CSV • SSRF-Safe Public URL • Library
                  </span>
                </div>
              </section>

              <section className="xr-card">
                <div className="xr-card-header">
                  <div>
                    <h2 className="xr-card-title">
                      Quick Launch — Multi-Sector Risk Benchmarks
                    </h2>
                    <p className="xr-card-desc">
                      Select any industry sector below to load its dataset into the
                      workspace or run a full explainable prediction immediately.
                    </p>
                  </div>
                  <button
                    type="button"
                    className="xr-btn-secondary"
                    onClick={() => setActiveView("library")}
                  >
                    View Full Dataset Library
                  </button>
                </div>

                <div className="xr-library-grid">
                  {libraryDatasets.map((ds) => (
                    <article key={ds.id} className="xr-dataset-card">
                      <div className="xr-dataset-card-top">
                        <span className="xr-sector-tag">{ds.sector}</span>
                        <span
                          className={`xr-task-tag ${
                            ds.task_type === "classification"
                              ? "xr-task-cls"
                              : "xr-task-reg"
                          }`}
                        >
                          {ds.task_type}
                        </span>
                      </div>
                      <h3 className="xr-dataset-title">{ds.name}</h3>
                      <p className="xr-dataset-desc">{ds.description}</p>
                      <div className="xr-dataset-stats">
                        <span>
                          Rows: <strong>{formatIndianNumber(ds.row_count, { maxFractionDigits: 0 })}</strong>
                        </span>
                        <span>
                          Cols: <strong>{ds.column_count}</strong>
                        </span>
                        <span>
                          Target: <code>{ds.target_column}</code>
                        </span>
                      </div>
                      <div className="xr-dataset-actions">
                        <button
                          type="button"
                          className="xr-btn-secondary xr-btn-sm"
                          onClick={() => handleUseLibraryDataset(ds.id)}
                        >
                          Configure
                        </button>
                        <button
                          type="button"
                          className="xr-btn-primary xr-btn-sm"                          onClick={() => handleRunLibraryDatasetNow(ds)}
                        >
                          Predict Risk Now
                        </button>
                      </div>
                    </article>
                  ))}
                </div>
              </section>
            </>
          )}

          {activeView === "workspace" && (
            <>
              <div className="xr-stepper" aria-label="Prediction workflow progress">
                <div
                  className={`xr-step ${
                    csvMeta ? "xr-step-done" : "xr-step-active"
                  }`}
                >
                  <span className="xr-step-num">{csvMeta ? "✓" : "1"}</span>
                  <span>Step 1: Select Data Source / Sector</span>
                </div>
                <span className="xr-step-arrow">→</span>
                <div
                  className={`xr-step ${
                    result
                      ? "xr-step-done"
                      : csvMeta
                      ? "xr-step-active"
                      : ""
                  }`}
                >
                  <span className="xr-step-num">{result ? "✓" : "2"}</span>
                  <span>Step 2: Configure Target &amp; Split</span>
                </div>
                <span className="xr-step-arrow">→</span>
                <div className={`xr-step ${result ? "xr-step-active" : ""}`}>
                  <span className="xr-step-num">3</span>
                  <span>Step 3: Train &amp; Get Explainable Prediction</span>
                </div>
              </div>

              <DatasetUploader
                sourceMode={sourceMode}
                onSourceModeChange={(mode) => {
                  setUiError(null);
                  setSourceMode(mode);
                }}
                file={file}
                csvUrl={csvUrl}
                onCsvUrlChange={setCsvUrl}
                onFetchUrlPreview={handleFetchUrlPreview}
                isFetchingUrl={isFetchingUrl}
                selectedLibraryDataset={selectedLibraryDataset}
                onOpenLibrary={() => setActiveView("library")}
                csvMeta={csvMeta}
                targetColumn={targetColumn}
                taskType={taskType}
                selectedModelType={selectedModelType}
                availableModels={availableModels}
                testSize={testSize}
                maxPredictions={maxPredictions}
                isSubmitting={isSubmitting}
                onFileChange={handleFileChange}
                onTargetChange={setTargetColumn}
                onTaskTypeChange={(nextTask) => {
                  setTaskType(nextTask);
                  const validIds = new Set((MODEL_CATALOG_BY_TASK[nextTask] || []).map((m) => m.id));
                  if (selectedModelType && !validIds.has(selectedModelType)) {
                    setSelectedModelType(null);
                  }
                }}
                onModelTypeChange={setSelectedModelType}
                onOpenBenchmark={() => setActiveView("benchmark")}
                onTestSizeChange={setTestSize}
                onMaxPredictionsChange={setMaxPredictions}
                onSubmit={handleSubmit}
                onReset={handleReset}
              />

              {isSubmitting && (
                <div className="xr-loading-banner" role="status" aria-live="polite">
                  <div className="xr-spinner" />
                  <div>
                    <strong>Running XRisk ML Pipeline...</strong>
                    <p>
                      Validating dataset, splitting train/test sets without data
                      leakage, fitting preprocessing on training data, training
                      baseline model, and computing explanations.
                    </p>
                  </div>
                </div>
              )}

              {result && !isSubmitting && (
                <div className="xr-results-stack">
                  <div className="xr-card" style={{ padding: "1rem 1.5rem" }}>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        flexWrap: "wrap",
                        gap: "0.75rem",
                      }}
                    >
                      <div>
                        <strong>Prediction Completed Successfully</strong> — View
                        dedicated visual feature breakdown in the{" "}
                        <em>Insights</em> tab or inspect full results below.
                      </div>
                      <button
                        type="button"
                        className="xr-btn-primary xr-btn-sm"
                        onClick={() => setActiveView("insights")}
                      >
                        Open Detailed Insights View →
                      </button>
                    </div>
                  </div>
                  <ResultsSummary result={result} />
                  <ExplainabilityPanel explanation={result.explanation} />
                  <PredictionsTable
                    taskType={result.task_type}
                    predictions={result.predictions}
                  />
                </div>
              )}
            </>
          )}

          {activeView === "library" && (
            <DatasetLibrary
              datasets={libraryDatasets}
              isLoading={isLoadingLibrary}
              selectedDatasetId={selectedLibraryDataset?.id || ""}
              onUseDataset={handleUseLibraryDataset}
              onRunDatasetNow={handleRunLibraryDatasetNow}
            />
          )}

          {activeView === "insights" && (
            <>
              {!result ? (
                <section className="xr-card">
                  <div className="xr-empty-state">
                    <h3>No Active Prediction Result Loaded</h3>
                    <p>
                      Run a prediction from the <strong>Predict Risk</strong>{" "}
                      workspace or choose a benchmark from the{" "}
                      <strong>Dataset Library</strong> to inspect model metrics,
                      standardized feature attributions, and instance-level drivers.
                    </p>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "center",
                        gap: "0.75rem",
                        marginTop: "1rem",
                      }}
                    >
                      <button
                        type="button"
                        className="xr-btn-primary"
                        onClick={() => setActiveView("workspace")}
                      >
                        Go to Predict Risk Workspace
                      </button>
                      <button
                        type="button"
                        className="xr-btn-secondary"
                        onClick={() => setActiveView("library")}
                      >
                        Browse Dataset Library
                      </button>
                    </div>
                  </div>
                </section>
              ) : (
                <div className="xr-results-stack">
                  <div className="xr-card" style={{ padding: "1rem 1.5rem" }}>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        flexWrap: "wrap",
                        gap: "0.75rem",
                      }}
                    >
                      <div>
                        <strong>Active Target:</strong>{" "}
                        <code>{result.target_column}</code> |{" "}
                        <strong>Model:</strong>{" "}
                        <code>{result.model?.name}</code>
                      </div>
                      <button
                        type="button"
                        className="xr-btn-secondary xr-btn-sm"
                        onClick={() => setActiveView("workspace")}
                      >
                        ← Predict Another Dataset
                      </button>
                    </div>
                  </div>
                  <ExplainabilityPanel explanation={result.explanation} />
                  <ResultsSummary result={result} />
                  <PredictionsTable
                    taskType={result.task_type}
                    predictions={result.predictions}
                  />
                </div>
              )}
            </>
          )}

          {activeView === "benchmark" && (
            <section className="xr-card">
              <div className="xr-card-header">                <div>
                  <h2 className="xr-card-title">Fair Multi-Model Benchmarking Studio</h2>
                  <p className="xr-card-desc">
                    Compare Linear Baselines against Random Forest &amp; Gradient Boosting on frozen holdout splits and K-Fold cross-validation without data leakage.
                  </p>
                </div>
                <button
                  id="xr-run-benchmark-btn"
                  type="button"
                  className="xr-btn-primary"
                  disabled={isBenchmarking}
                  onClick={() => handleRunBenchmark()}
                >
                  {isBenchmarking ? "Benchmarking Models..." : "Run Fair Model Benchmark"}
                </button>
              </div>
              {benchmarkError && (
                <div className="xr-alert xr-alert-error" role="alert">
                  <strong>{benchmarkError.title}:</strong> {benchmarkError.message}
                </div>
              )}
              {benchmarkResult?.validation_config?.small_sample_cv_warning && (
                <div className="xr-alert xr-alert-warn" role="alert">
                  <strong>Small-Dataset Reliability Warning:</strong>{" "}
                  {benchmarkResult.validation_config.cv_reliability_note}
                </div>
              )}
              {benchmarkResult && (
                <div className="xr-table-wrap">
                  <table className="xr-table">
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>Status</th>
                        <th>CV Metrics (Mean ± Std)</th>
                        <th>Holdout</th>
                        <th>Latency (ms)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(benchmarkResult.candidates || []).map((cand) => (
                        <tr key={cand.model_type}>
                          <td>{cand.model_name || cand.model_type}</td>
                          <td>{cand.status}</td>
                          <td>{JSON.stringify(cand.cv_metrics || {})}</td>
                          <td>{JSON.stringify(cand.holdout_metrics || {})}</td>
                          <td>{cand.holdout_train_time_ms ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          )}

          {activeView === "history" && (
            <section className="xr-card">
              <div className="xr-card-header">
                <div>
                  <h2 className="xr-card-title">Session Prediction History</h2>
                  <p className="xr-card-desc">
                    Every row below reflects a real prediction run executed in your
                    current browser session (no fabricated records).
                  </p>
                </div>
                {runHistory.length > 0 && (
                  <button
                    type="button"
                    className="xr-btn-secondary xr-btn-sm"
                    onClick={clearHistory}
                  >
                    Clear Session History
                  </button>
                )}
              </div>

              {runHistory.length === 0 ? (
                <div className="xr-empty-state">
                  <p>
                    No prediction runs have been executed in this session yet.
                  </p>
                  <button
                    type="button"
                    className="xr-btn-primary xr-btn-sm"
                    onClick={() => setActiveView("workspace")}
                  >
                    Run Your First Prediction
                  </button>
                </div>
              ) : (
                <div className="xr-table-wrap">
                  <table className="xr-table">
                    <thead>
                      <tr>
                        <th>Time</th>
                        <th>Dataset / Source</th>
                        <th>Sector</th>
                        <th>Target Column</th>
                        <th>Task Type</th>
                        <th>Holdout Summary</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {runHistory.map((item) => (
                        <tr key={item.id}>
                          <td>{item.timestamp}</td>
                          <td>
                            <strong>{item.datasetName}</strong>
                          </td>
                          <td>
                            <span className="xr-sector-tag">{item.sector}</span>
                          </td>
                          <td>
                            <code>{item.targetColumn}</code>
                          </td>
                          <td>{item.taskType}</td>
                          <td>{item.primaryMetric}</td>
                          <td>
                            <div className="xr-history-actions">
                              <button
                                type="button"
                                className="xr-btn-secondary xr-btn-sm"
                                onClick={() => {
                                  setResult(item.result);
                                  setActiveView("insights");
                                }}
                              >
                                View Insights
                              </button>
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          )}

          {activeView === "about" && (
            <section className="xr-card">
              <div className="xr-card-header">
                <div>
                  <h2 className="xr-card-title">
                    About XRisk — Explainable Machine Learning Framework
                  </h2>
                  <p className="xr-card-desc">
                    Final-year engineering project designed for transparent,
                    sector-independent tabular risk prediction and explainability.
                  </p>
                </div>
              </div>

              <div className="xr-about-grid">
                <div className="xr-stat-box">
                  <span className="xr-stat-label">1. Leakage-Free Preprocessing</span>
                  <strong className="xr-stat-val">Train-Split-Only Fitting</strong>
                  <p className="xr-stat-note">
                    Datasets are partitioned into train and holdout test splits
                    before computing median imputers, Z-score scalers, or categorical
                    one-hot vocabularies—eliminating test-set leakage.
                  </p>
                </div>

                <div className="xr-stat-box">
                  <span className="xr-stat-label">2. Task-Adaptive Modeling</span>
                  <strong className="xr-stat-val">
                    Classification &amp; Regression
                  </strong>
                  <p className="xr-stat-note">
                    Automatically detects discrete vs. continuous targets and trains
                    L2-regularized Logistic Regression (with Brier calibration score)
                    or Ridge Regression (with MAE, RMSE, and R²).
                  </p>
                </div>

                <div className="xr-stat-box">
                  <span className="xr-stat-label">3. Transparent Attribution</span>
                  <strong className="xr-stat-val">
                    Global &amp; Local Explanations
                  </strong>
                  <p className="xr-stat-note">
                    Computes normalized global feature importances and per-instance
                    local feature contributions while clearly distinguishing
                    statistical association from causation.
                  </p>
                </div>

                <div className="xr-stat-box">
                  <span className="xr-stat-label">4. Multi-Source &amp; SSRF Guard</span>
                  <strong className="xr-stat-val">
                    Upload, Public URL &amp; 6 Sectors
                  </strong>
                  <p className="xr-stat-note">
                    Supports local CSV drag-and-drop, SSRF-hardened public URL
                    fetching (blocking private/loopback IPs), and 6 built-in
                    industry benchmark datasets.
                  </p>
                </div>
              </div>
            </section>
          )}
        </main>

        <footer className="xr-footer">
          <span>
            XRisk — Explainable Machine Learning Framework for Reliable Risk Prediction
          </span>
          <span>API Endpoint: {getApiBaseUrl()}</span>
        </footer>
      </div>
    </div>
  );
}