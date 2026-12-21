import { extractCsvMetadata } from "/src/utils/csvParser.js";
import {
  getApiBaseUrl,
  getAuthToken,
  clearAuthToken,
  registerAccount,
  loginAccount,
  fetchCurrentUser,
  logoutAccount,
  fetchBackendHealth,
  fetchDatasetLibrary,
  fetchDatasetById,
  previewCsvFromUrl,
  importDatasetToLibrary,
  deleteDatasetFromLibrary,
  runPredictionRequest,
  runModelBenchmarkRequest,
  fetchPredictionHistory,
  fetchPredictionHistoryRecord,
  deletePredictionHistoryRecord,
  clearPredictionHistory,
} from "/src/api/xriskApi.js";
import {
  formatIndianDateTime,
  formatIndianNumber,
  formatInrCurrency,
  formatLocalizedRegressionOutput,
  isInrMonetaryUnit,
} from "/src/utils/localeFormatters.js";
import {
  RISK_TIER_SPECS,
  buildClassificationCurveGeometry,
  buildConfusionHeatmapData,
  renderBenchmarkComparisonSvgHtml,
  renderDivergingAttributionSvgHtml,
  renderHorizontalImportanceSvgHtml,
  renderRegressionScatterPairHtml,
  renderResidualHistogramSvgHtml,
  renderSemiCircularRiskGaugeHtml,
  renderStackedRiskDistributionBarHtml,
} from "/src/utils/riskCharts.js";

export {
  formatIndianDateTime,
  formatIndianNumber,
  formatInrCurrency,
  formatLocalizedRegressionOutput,
  isInrMonetaryUnit,
};

const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
const UI_PREFS_STORAGE_KEY = "xrisk_ui_prefs_v1";
const ACTIVE_VIEW_SESSION_KEY = "xrisk_active_view_v1";
const PROTECTED_VIEWS = new Set([
  "dashboard",
  "workspace",
  "library",
  "explainability",
  "insights",
  "benchmark",
  "history",
]);
const RESTORABLE_VIEWS = new Set([
  "dashboard",
  "workspace",
  "library",
  "explainability",
  "insights",
  "benchmark",
  "history",
  "about",
]);

function persistActiveViewSession(view) {
  try {
    if (typeof window !== "undefined" && window.sessionStorage && view) {
      window.sessionStorage.setItem(ACTIVE_VIEW_SESSION_KEY, String(view));
    }
  } catch (_err) {
    // Ignore storage restrictions
  }
}

function readActiveViewSession() {
  try {
    if (typeof window !== "undefined" && window.sessionStorage) {
      const v = window.sessionStorage.getItem(ACTIVE_VIEW_SESSION_KEY);
      if (v && RESTORABLE_VIEWS.has(v)) return v;
    }
  } catch (_err) {
    // Ignore storage restrictions
  }
  return null;
}

function clearActiveViewSession() {
  try {
    if (typeof window !== "undefined" && window.sessionStorage) {
      window.sessionStorage.removeItem(ACTIVE_VIEW_SESSION_KEY);
    }
  } catch (_err) {
    // Ignore storage restrictions
  }
}

function scrubSensitiveLocalStorage() {
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      window.localStorage.removeItem("xrisk_run_history_v1");
      window.localStorage.removeItem("xrisk_prediction_history_v2");
      window.localStorage.removeItem("xrisk_history");
    }
  } catch (_err) {
    // Ignore storage errors
  }
}

function loadUiPrefs() {
  scrubSensitiveLocalStorage();
  try {
    const raw = window.localStorage.getItem(UI_PREFS_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return {};
    return {
      preferredSector: typeof parsed.preferredSector === "string" ? parsed.preferredSector : "Healthcare",
      assistantMinimized: Boolean(parsed.assistantMinimized),
      preferredXaiMethod:
        parsed.preferredXaiMethod === "coefficients" ||
        parsed.preferredXaiMethod === "shap" ||
        parsed.preferredXaiMethod === "lime"
          ? parsed.preferredXaiMethod
          : "shap",
    };
  } catch (_err) {
    return {};
  }
}

function saveUiPrefs(patch) {
  try {
    const current = loadUiPrefs();
    const next = {
      preferredSector: patch.preferredSector ?? current.preferredSector ?? "Healthcare",
      assistantMinimized: patch.assistantMinimized ?? current.assistantMinimized ?? false,
      preferredXaiMethod: patch.preferredXaiMethod ?? current.preferredXaiMethod ?? "shap",
    };
    window.localStorage.setItem(UI_PREFS_STORAGE_KEY, JSON.stringify(next));
  } catch (_err) {
    // Ignore storage quota errors
  }
}

export const ALL_12_SECTORS = [
  "Healthcare",
  "Finance & Banking",
  "Education",
  "Cybersecurity",
  "Environment & Climate",
  "Manufacturing & Industry",
  "Agriculture",
  "Transportation & Logistics",
  "Energy",
  "Retail & E-commerce",
  "Government & Public Services",
  "Other / Custom",
];

const SECTOR_MOTTOS = {
  "Healthcare": "Predicting health risks for a healthier tomorrow.",
  "Finance & Banking": "Assessing credit exposure and default risk.",
  "Education": "Identifying academic friction and retention hurdles.",
  "Cybersecurity": "Proactive threat detection and anomaly prevention.",
  "Environment & Climate": "Modeling air quality and ecological exposures.",
  "Manufacturing & Industry": "Predictive maintenance for zero unplanned downtime.",
  "Agriculture": "Optimizing seasonal yields and resource stewardship.",
  "Transportation & Logistics": "Mitigating freight delays and transit bottlenecks.",
  "Energy": "Balancing grid capacity and peak consumption load.",
  "Retail & E-commerce": "Minimizing churn and optimizing order satisfaction.",
  "Government & Public Services": "Forecasting civic demand for agile public services.",
  "Other / Custom": "General-purpose explainable risk prediction.",
};

const SECTOR_INFO = {
  "Healthcare": {
    sectorId: "healthcare",
    image: "/assets/sectors/healthcare.jpg",
    defaultDatasetId: "healthcare_clinical_risk",
    taskBadge: "Classification",
    tasks: "Clinical risk stratification, 30-day hospital readmission, and patient outcome modeling.",
    icon: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>`,
  },
  "Finance & Banking": {
    sectorId: "finance",
    image: "/assets/sectors/finance.jpg",
    defaultDatasetId: "financial_credit_loss",
    taskBadge: "Regression",
    tasks: "Expected credit loss estimation, loan default probability, and portfolio risk scoring.",
    icon: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>`,
  },
  "Education": {
    sectorId: "education",
    image: "/assets/sectors/education.jpg",
    defaultDatasetId: "education_dropout_risk",
    taskBadge: "Classification",
    tasks: "Student retention analytics, dropout early-warning classification, and academic risk.",
    icon: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/></svg>`,
  },
  "Cybersecurity": {
    sectorId: "cybersecurity",
    image: "/assets/sectors/cybersecurity.jpg",
    defaultDatasetId: "cybersecurity_intrusion_risk",
    taskBadge: "Classification",
    tasks: "Network intrusion detection, anomaly classification, and authentication threat scoring.",
    icon: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>`,
  },
  "Environment & Climate": {
    sectorId: "environment",
    image: "/assets/sectors/environment.jpg",
    defaultDatasetId: "environment_air_quality_index",
    taskBadge: "Regression",
    tasks: "Urban Air Quality Index (AQI) forecasting, particulate hazard, and climate exposure.",
    icon: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z"/></svg>`,
  },
  "Manufacturing & Industry": {
    sectorId: "manufacturing",
    image: "/assets/sectors/manufacturing.jpg",
    defaultDatasetId: "manufacturing_equipment_failure",
    taskBadge: "Classification",
    tasks: "CNC predictive maintenance, equipment failure alerts, and industrial telemetry.",
    icon: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>`,
  },
  "Agriculture": {
    sectorId: "agriculture",
    image: "/assets/sectors/agriculture.jpg",
    defaultDatasetId: "agriculture_crop_yield",
    taskBadge: "Regression",
    tasks: "Seasonal crop yield modeling, soil nutrient telemetry, and irrigation efficiency.",
    icon: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/></svg>`,
  },
  "Transportation & Logistics": {
    sectorId: "transportation",
    image: "/assets/sectors/transportation.jpg",
    defaultDatasetId: "logistics_delivery_delay",
    taskBadge: "Classification",
    tasks: "Freight delivery delay risk, port congestion impact, and route transit variance.",
    icon: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><rect x="1" y="3" width="15" height="13"/><polygon points="16 8 20 8 23 11 23 16 16 16 16 8"/><circle cx="5.5" cy="18.5" r="2.5"/><circle cx="18.5" cy="18.5" r="2.5"/></svg>`,
  },
  "Energy": {
    sectorId: "energy",
    image: "/assets/sectors/energy.jpg",
    defaultDatasetId: "energy_grid_consumption",
    taskBadge: "Regression",
    tasks: "Regional grid peak-load (MW) forecasting, renewable share, and substation strain.",
    icon: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>`,
  },
  "Retail & E-commerce": {
    sectorId: "retail",
    image: "/assets/sectors/retail.jpg",
    defaultDatasetId: "retail_customer_churn",
    taskBadge: "Classification",
    tasks: "Customer churn classification, order return-rate risk, and retention analytics.",
    icon: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><circle cx="9" cy="21" r="1"/><circle cx="20" cy="21" r="1"/><path d="M1 1h4l2.68 13.39a2 2 0 0 0 2 1.61h9.72a2 2 0 0 0 2-1.61L23 6H6"/></svg>`,
  },
  "Government & Public Services": {
    sectorId: "government",
    image: "/assets/sectors/government.jpg",
    defaultDatasetId: "government_service_demand",
    taskBadge: "Regression",
    tasks: "Civic service demand forecasting, municipal planning, and program outcomes.",
    icon: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><line x1="3" y1="22" x2="21" y2="22"/><line x1="6" y1="18" x2="6" y2="11"/><line x1="10" y1="18" x2="10" y2="11"/><line x1="14" y1="18" x2="14" y2="11"/><line x1="18" y1="18" x2="18" y2="11"/><polygon points="12 2 20 7 4 7"/></svg>`,
  },
  "Other / Custom": {
    sectorId: "custom",
    image: "/assets/sectors/custom.jpg",
    defaultDatasetId: "custom_general_risk_benchmark",
    taskBadge: "Flexible CSV",
    tasks: "User-uploaded CSV datasets and custom cross-domain tabular risk modeling.",
    icon: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>`,
  },
};

const SHIELD_LOGO_SVG = `<svg class="xr-shield-logo" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><defs><linearGradient id="xr-logo-grad" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#E11D48"/><stop offset="100%" stop-color="#FB7185"/></linearGradient></defs><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" fill="url(#xr-logo-grad)" stroke="#E11D48"/><path d="m9 12 2 2 4-4" stroke="#100A0D" stroke-width="2.5"/></svg>`;

const NAV_ICONS = {
  landing: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg>`,
  dashboard: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>`,
  workspace: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>`,
  library: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>`,
  explainability: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>`,
  benchmark: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><path d="M3 3v18h18"/><rect x="7" y="10" width="3" height="7"/><rect x="12" y="6" width="3" height="11"/><rect x="17" y="13" width="3" height="4"/></svg>`,
  insights: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>`,
  history: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><path d="M3 3v5h5"/><path d="M3.05 13A9 9 0 1 0 6 5.3L3 8"/><polyline points="12 7 12 12 15 15"/></svg>`,
  about: `<svg class="xr-icon-svg" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>`,
};

const PAGE_METADATA = {
  landing: {
    breadcrumb: "Platform / Home",
    title: "An Explainable Machine Learning Framework for Reliable Risk Prediction",
    subtitle: "Predict. Understand. Decide with Confidence.",
  },
  dashboard: {
    breadcrumb: "Platform / Executive Overview",
    title: "Executive Overview & Multi-Sector Analytics",
    subtitle:
      "Live system telemetry, 12-sector dataset coverage, and real session prediction activity.",
  },
  workspace: {
    breadcrumb: "Platform / Predict Risk",
    title: "Predict Risk",
    subtitle:
      "Select a sector and provide the required details to get risk prediction with explanations.",
  },
  library: {
    breadcrumb: "Platform / 12-Sector Dataset Library",
    title: "12-Sector Dataset Explorer & Persistent Import Studio",
    subtitle:
      "Browse built-in benchmarks across all 12 domains or persist and manage user-uploaded CSVs and external URLs.",
  },
  explainability: {
    breadcrumb: "Platform / Insights",
    title: "Why This Prediction?",
    subtitle:
      "Explainable AI insights showing the most important factors for this prediction.",
  },
  benchmark: {
    breadcrumb: "Platform / Model Benchmark",
    title: "Multi-Model Benchmark & Empirical Validation",
    subtitle:
      "Fair side-by-side comparison across linear baselines, Random Forest, and Gradient Boosting using frozen splits and fold-isolated preprocessing.",
  },
  insights: {
    breadcrumb: "Platform / Insights & Metrics",
    title: "Data Visualizations, EDA & Holdout Diagnostics",
    subtitle:
      "4-Level Risk Distribution, ROC & Precision-Recall Curves, Calibration Plots, and Confusion Matrix.",
  },
  history: {
    breadcrumb: "Platform / Prediction History",
    title: "Prediction History",
    subtitle:
      "View your past predictions across different sectors.",
  },
  about: {
    breadcrumb: "Platform / About",
    title: "About the Project",
    subtitle:
      "An Explainable Machine Learning Framework for Reliable Risk Prediction",
  },
  auth: {
    breadcrumb: "Platform / Authentication",
    title: "Secure Session Access",
    subtitle:
      "Sign in or create an account to access private prediction history, custom datasets, and risk analysis.",
  },
};

const METRIC_LABELS = {
  accuracy: { label: "Holdout Accuracy", desc: "Fraction of held-out test records classified correctly" },
  precision_macro: { label: "Macro Precision", desc: "Unweighted mean precision across all target classes" },
  recall_macro: { label: "Macro Recall", desc: "Unweighted mean sensitivity across all target classes" },
  f1_macro: { label: "Macro F1 Score", desc: "Harmonic mean of macro precision and macro recall" },
  roc_auc: { label: "Binary ROC-AUC", desc: "Area under the Receiver Operating Characteristic curve" },
  brier_score: { label: "Brier Calibration Error", desc: "Mean squared probability error on holdout set (lower is better)" },
  mae: { label: "Mean Absolute Error (MAE)", desc: "Average absolute difference between actual and predicted values" },
  mse: { label: "Mean Squared Error (MSE)", desc: "Average squared prediction error on holdout test set" },
  rmse: { label: "Root Mean Squared Error (RMSE)", desc: "Standard deviation of prediction residuals in target units" },
  r2: { label: "R² Coefficient of Determination", desc: "Proportion of target variance captured by the model (1.0 is ideal)" },
  explained_variance: { label: "Explained Variance Score", desc: "Fraction of target variance explained independent of residual bias" },
};

const _initialUiPrefs = loadUiPrefs();

const state = {
  activeView: "landing",
  showDemoModal: false, // "landing" | "dashboard" | "workspace" | "library" | "explainability" | "insights" | "history" | "about" | "auth"
  authUser: null,
  authMode: "login", // "login" | "register"
  authLoading: false,
  authChecking: false,
  authError: null,
  authNotice: null,
  pendingPostAuthView: null,
  wizardStep: 1, // 1: SELECT DATA | 2: ENTER DETAILS | 3: GET PREDICTION
  wizardSectorFilter: "All",
  sourceMode: "library", // "upload" | "url" | "library"
  selectedSectorForUpload: _initialUiPrefs.preferredSector || "Healthcare",
  importName: "",
  importDescription: "",
  isSavingImport: false,
  importSuccessMsg: null,
  libraryNoticeMsg: null,

  healthStatus: null,
  healthError: null,
  libraryDatasets: [],
  sectorsCatalog: [],
  isLoadingLibrary: false,

  selectedSectorFilter: "All",
  selectedTaskFilter: "All",
  selectedOriginFilter: "All",
  sortBy: "sector",
  searchQuery: "",
  previewModalDataset: null,

  selectedLibraryDataset: null,
  file: null,
  csvUrl: "",
  isFetchingUrl: false,
  csvMeta: null,
  columnSchema: [],
  customInputRecord: {},
  targetColumn: "",
  taskType: "auto",
  selectedModelType: null, // null preserves backend baseline default ("L2_Logistic_Regression" / "Ridge_Linear_Regression")
  testSize: 0.2,
  maxPredictions: 25,

  isSubmitting: false,
  uiError: null,
  result: null,
  benchmarkResult: null,
  isBenchmarking: false,
  benchmarkError: null,
  benchmarkCvFolds: 5,
  benchmarkRandomSeed: 42,
  benchmarkMetricKey: null,
  selectedInstanceIndex: -1, // -1 = Step 2 custom input record (primary_prediction), 0..N = holdout test row
  activeXaiMethod: _initialUiPrefs.preferredXaiMethod || "shap", // "coefficients" | "shap" | "lime"
  xaiFallbackNotice: null,
  runHistory: [], // Session-scoped in-memory history (never written to localStorage)
  // Phase 4C / 7B: Authenticated Server-backed History
  historySource: "server",
  historyLoading: false,
  historyError: null,
  historyPage: 1,
  historyLimit: 10,
  historyTotalPages: 1,
  historyTotalCount: 0,
  historySectorFilter: "All",
  serverHistory: [],
  pendingDeleteTarget: null,
  isDeletingHistory: false,
  userAssistantOverride: null, // null = auto-sync with sector; otherwise assistant.id
  assistantMinimized: Boolean(_initialUiPrefs.assistantMinimized),
  showAssistantModal: false,
};

// =========================================================================
// PHASE 2: SECTOR-BASED AI ASSISTANT SYSTEM
// =========================================================================
export const AI_ASSISTANTS = [
  {
    id: "aoi",
    name: "Dr. Ananya",
    title: "Medical AI Researcher",
    sector: "Healthcare",
    image: "/assets/assistants/aoi.jpg",
    environment: "Clinical Research Center & ICU Telemetry Lab",
    theme: "#22D3EE",
    secondaryTheme: "#10b981",
    badgeBg: "rgba(34, 211, 238, 0.15)",
    quote: "Preserving human life requires explainable evidence. Every clinical feature holds diagnostic weight.",
    bio: "Clinical intelligence specialist in electronic health records, 30-day readmission prediction, and ICU physiological risk stratification.",
    specialties: ["Clinical Risk Stratification", "Biomarker Analytics", "Linear Feature Attribution"],
    avatarSvg: `<svg class="xr-assistant-avatar" viewBox="0 0 160 160" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="g_aoi_bg" cx="50%" cy="45%" r="65%">
      <stop offset="0%" stop-color="#22D3EE" stop-opacity="0.32" />
      <stop offset="65%" stop-color="#180F14" stop-opacity="0.88" />
      <stop offset="100%" stop-color="#100A0D" stop-opacity="0.98" />
    </radialGradient>
    <linearGradient id="g_aoi_hair" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#94a3b8" />
      <stop offset="100%" stop-color="#475569" />
    </linearGradient>
    <linearGradient id="g_aoi_eye" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#E11D48" />
      <stop offset="100%" stop-color="#100A0D" />
    </linearGradient>
    <linearGradient id="g_aoi_acc" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#22D3EE" />
      <stop offset="100%" stop-color="#FFF1F2" />
    </linearGradient>
    <pattern id="g_aoi_grid" width="10" height="10" patternUnits="userSpaceOnUse">
      <path d="M 10 0 L 0 0 0 10" fill="none" stroke="#22D3EE" stroke-width="0.35" stroke-opacity="0.25" />
    </pattern>
  </defs>

  <!-- Background Base & Cyber Grid -->
  <circle cx="80" cy="80" r="74" fill="url(#g_aoi_bg)" />
  <circle cx="80" cy="80" r="74" fill="url(#g_aoi_grid)" />

  <!-- Outer Holographic Rings -->
  <circle cx="80" cy="80" r="72" stroke="#22D3EE" stroke-width="1.2" stroke-opacity="0.45" stroke-dasharray="8 4" />
  <circle cx="80" cy="80" r="67" stroke="#22D3EE" stroke-width="0.8" stroke-opacity="0.25" />
  <circle cx="80" cy="80" r="76" stroke="#22D3EE" stroke-width="1.5" stroke-opacity="0.3" stroke-dasharray="24 12" />

  <!-- Corner Telemetry Brackets -->
  <path d="M 22 42 L 22 22 L 42 22" stroke="#22D3EE" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 42 L 138 22 L 118 22" stroke="#22D3EE" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 22 118 L 22 138 L 42 138" stroke="#22D3EE" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 118 L 138 138 L 118 138" stroke="#22D3EE" stroke-width="1.5" stroke-opacity="0.7" fill="none" />

  <!-- Character Back Hair -->
  <path d="M 44 58 C 42 96 52 114 62 120 L 98 120 C 108 114 118 96 116 58 C 116 38 100 28 80 28 C 60 28 44 38 44 58 Z" fill="#334155" />

  <!-- Neck & Base Collar -->
  <path d="M 72 96 L 88 96 L 93 118 L 67 118 Z" fill="#ffd8c2" />
  <path d="M 72 98 L 88 98 L 86 108 L 74 108 Z" fill="#f0be9f" />

  <!-- Shoulders & Uniform -->
  
          <!-- Clinical White Scientist Coat with Cyan Lapels -->
          <path d="M 38 148 L 48 114 L 68 116 L 80 138 L 92 116 L 112 114 L 122 148 Z" fill="#f8fafc" />
          <path d="M 68 116 L 80 138 L 92 116 L 88 96 L 72 96 Z" fill="#0f172a" />
          <path d="M 48 114 L 68 116 L 74 148 L 38 148 Z" stroke="#FB7185" stroke-width="1.2" stroke-opacity="0.8" fill="#e2e8f0" />
          <path d="M 112 114 L 92 116 L 86 148 L 122 148 Z" stroke="#FB7185" stroke-width="1.2" stroke-opacity="0.8" fill="#e2e8f0" />
          <!-- Medical Caduceus / Vital Telemetry Pin -->
          <circle cx="58" cy="128" r="3" fill="#FB7185" />
          <path d="M 55 128 L 61 128 M 58 125 L 58 131" stroke="#060b19" stroke-width="1.2" />
        

  <!-- Face / Jaw Silhouette -->
  <path d="M 52 64 C 52 86 62 102 80 108 C 98 102 108 86 108 64 C 108 48 98 42 80 42 C 62 42 52 48 52 64 Z" fill="#ffe9dc" />
  
  <!-- Subtle Anime Blush -->
  <ellipse cx="63" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />
  <ellipse cx="97" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />

  <!-- Nose & Mouth -->
  <path d="M 79 84 L 81 87" stroke="#d49a7a" stroke-width="1.2" stroke-linecap="round" />
  <path d="M 76 95 Q 80 97 84 95" stroke="#ba6858" stroke-width="1.4" stroke-linecap="round" fill="none" />

  <!-- Left Eye -->
  <g>
    <path d="M 58 64 Q 67 61 74 65" stroke="#475569" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 59 70 Q 67 66 74 71" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="67" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="67" cy="74.5" rx="4.5" ry="5" fill="url(#g_aoi_eye)" />
    <circle cx="67" cy="75" r="2.2" fill="#080c16" />
    <circle cx="65" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="68.5" cy="76" r="0.8" fill="#22D3EE" />
    <path d="M 62 78 Q 67 80 72 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Right Eye -->
  <g>
    <path d="M 86 65 Q 93 61 102 64" stroke="#475569" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 86 71 Q 93 66 101 70" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="93" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="93" cy="74.5" rx="4.5" ry="5" fill="url(#g_aoi_eye)" />
    <circle cx="93" cy="75" r="2.2" fill="#080c16" />
    <circle cx="91" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="94.5" cy="76" r="0.8" fill="#22D3EE" />
    <path d="M 88 78 Q 93 80 98 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Front Hair & Bangs -->
  
              <!-- Sleek Parted Fringe -->
              <path d="M 46 54 Q 60 40 80 40 Q 100 40 114 54 Q 106 68 100 76 Q 96 52 82 50 Q 74 52 60 76 Q 52 68 46 54 Z" fill="url(#g_aoi_hair)" />
              <path d="M 72 42 Q 80 34 88 42 Q 82 56 80 62 Q 78 56 72 42 Z" fill="#64748b" />
              <!-- Specular Gloss -->
              <path d="M 54 48 Q 78 38 106 48" stroke="#e2e8f0" stroke-width="1.8" stroke-linecap="round" stroke-opacity="0.6" fill="none" />
            

  <!-- Cybernetic Optical Gear / Specialized Device -->
  
          <!-- Cyan Medical Optical Monocle HUD (Right Eye) -->
          <circle cx="93" cy="74" r="9.5" stroke="#FB7185" stroke-width="1.5" fill="#FB7185" fill-opacity="0.15" />
          <circle cx="93" cy="74" r="12" stroke="#FB7185" stroke-width="0.8" stroke-dasharray="3 2" fill="none" />
          <!-- ECG Pulse Wave Overlay -->
          <path d="M 85 74 L 88 74 L 90 71 L 92 78 L 94 73 L 96 75 L 101 75" stroke="#FB7185" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round" fill="none" />
          <path d="M 102 74 L 112 70" stroke="#FB7185" stroke-width="1.2" />
          <rect x="110" y="67" width="5" height="6" rx="1" fill="#FB7185" />
        

  <!-- Holographic Ambient Ring Overlay -->
  <circle cx="80" cy="80" r="74" stroke="url(#g_aoi_acc)" stroke-width="1.5" stroke-opacity="0.5" fill="none" />
  
  <!-- Status Scanline Ray -->
  <line x1="20" y1="130" x2="140" y2="130" stroke="#22D3EE" stroke-width="0.6" stroke-opacity="0.3" stroke-dasharray="4 2" />
</svg>`
  },
  {
    id: "vance",
    name: "Arjun",
    title: "Financial Risk Analyst",
    sector: "Finance & Banking",
    image: "/assets/assistants/vance.jpg",
    environment: "Quantitative Trading & Investment Banking Boardroom",
    theme: "#F59E0B",
    secondaryTheme: "#3b82f6",
    badgeBg: "rgba(245, 158, 11, 0.15)",
    quote: "Capital exposure is quantifiable. Let's inspect credit spread variance and default sensitivities.",
    bio: "Quantitative credit specialist modeling expected credit loss (ECL), delinquency probabilities, and corporate counterparty exposures.",
    specialties: ["Expected Credit Loss (ECL)", "Default Probability", "Stress Testing Variance"],
    avatarSvg: `<svg class="xr-assistant-avatar" viewBox="0 0 160 160" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="g_vance_bg" cx="50%" cy="45%" r="65%">
      <stop offset="0%" stop-color="#F59E0B" stop-opacity="0.32" />
      <stop offset="65%" stop-color="#180F14" stop-opacity="0.88" />
      <stop offset="100%" stop-color="#100A0D" stop-opacity="0.98" />
    </radialGradient>
    <linearGradient id="g_vance_hair" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#334155" />
      <stop offset="100%" stop-color="#0f172a" />
    </linearGradient>
    <linearGradient id="g_vance_eye" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#f59e0b" />
      <stop offset="100%" stop-color="#100A0D" />
    </linearGradient>
    <linearGradient id="g_vance_acc" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F59E0B" />
      <stop offset="100%" stop-color="#FFF1F2" />
    </linearGradient>
    <pattern id="g_vance_grid" width="10" height="10" patternUnits="userSpaceOnUse">
      <path d="M 10 0 L 0 0 0 10" fill="none" stroke="#F59E0B" stroke-width="0.35" stroke-opacity="0.25" />
    </pattern>
  </defs>

  <!-- Background Base & Cyber Grid -->
  <circle cx="80" cy="80" r="74" fill="url(#g_vance_bg)" />
  <circle cx="80" cy="80" r="74" fill="url(#g_vance_grid)" />

  <!-- Outer Holographic Rings -->
  <circle cx="80" cy="80" r="72" stroke="#F59E0B" stroke-width="1.2" stroke-opacity="0.45" stroke-dasharray="8 4" />
  <circle cx="80" cy="80" r="67" stroke="#F59E0B" stroke-width="0.8" stroke-opacity="0.25" />
  <circle cx="80" cy="80" r="76" stroke="#F59E0B" stroke-width="1.5" stroke-opacity="0.3" stroke-dasharray="24 12" />

  <!-- Corner Telemetry Brackets -->
  <path d="M 22 42 L 22 22 L 42 22" stroke="#F59E0B" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 42 L 138 22 L 118 22" stroke="#F59E0B" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 22 118 L 22 138 L 42 138" stroke="#F59E0B" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 118 L 138 138 L 118 138" stroke="#F59E0B" stroke-width="1.5" stroke-opacity="0.7" fill="none" />

  <!-- Character Back Hair -->
  <path d="M 48 58 C 46 90 54 110 64 116 L 96 116 C 106 110 114 90 112 58 C 112 36 98 26 80 26 C 62 26 48 36 48 58 Z" fill="#090d16" />

  <!-- Neck & Base Collar -->
  <path d="M 72 96 L 88 96 L 93 118 L 67 118 Z" fill="#ffd8c2" />
  <path d="M 72 98 L 88 98 L 86 108 L 74 108 Z" fill="#f0be9f" />

  <!-- Shoulders & Uniform -->
  
          <!-- Bespoke Charcoal Cyber Suit with Gold Silk Tie -->
          <path d="M 38 148 L 48 114 L 68 116 L 80 148 L 92 116 L 112 114 L 122 148 Z" fill="#1e293b" />
          <path d="M 68 116 L 80 148 L 92 116 L 88 96 L 72 96 Z" fill="#0f172a" />
          <!-- White Shirt Collar -->
          <polygon points="72,96 80,114 74,116 68,102" fill="#f8fafc" />
          <polygon points="88,96 80,114 86,116 92,102" fill="#f8fafc" />
          <!-- Gold Luminescent Tie -->
          <polygon points="78,114 82,114 84,142 80,148 76,142" fill="#f59e0b" />
          <line x1="80" y1="114" x2="80" y2="148" stroke="#fef3c7" stroke-width="0.8" />
        

  <!-- Face / Jaw Silhouette -->
  <path d="M 52 64 C 52 86 62 102 80 108 C 98 102 108 86 108 64 C 108 48 98 42 80 42 C 62 42 52 48 52 64 Z" fill="#ffe9dc" />
  
  <!-- Subtle Anime Blush -->
  <ellipse cx="63" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />
  <ellipse cx="97" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />

  <!-- Nose & Mouth -->
  <path d="M 79 84 L 81 87" stroke="#d49a7a" stroke-width="1.2" stroke-linecap="round" />
  <path d="M 76 95 Q 80 97 84 95" stroke="#ba6858" stroke-width="1.4" stroke-linecap="round" fill="none" />

  <!-- Left Eye -->
  <g>
    <path d="M 58 64 Q 67 61 74 65" stroke="#0f172a" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 59 70 Q 67 66 74 71" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="67" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="67" cy="74.5" rx="4.5" ry="5" fill="url(#g_vance_eye)" />
    <circle cx="67" cy="75" r="2.2" fill="#080c16" />
    <circle cx="65" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="68.5" cy="76" r="0.8" fill="#F59E0B" />
    <path d="M 62 78 Q 67 80 72 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Right Eye -->
  <g>
    <path d="M 86 65 Q 93 61 102 64" stroke="#0f172a" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 86 71 Q 93 66 101 70" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="93" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="93" cy="74.5" rx="4.5" ry="5" fill="url(#g_vance_eye)" />
    <circle cx="93" cy="75" r="2.2" fill="#080c16" />
    <circle cx="91" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="94.5" cy="76" r="0.8" fill="#F59E0B" />
    <path d="M 88 78 Q 93 80 98 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Front Hair & Bangs -->
  
              <!-- Sharp Slicked Back Hair -->
              <path d="M 50 56 Q 66 36 80 34 Q 94 36 110 56 Q 102 46 92 44 Q 80 44 68 46 Q 58 48 50 56 Z" fill="url(#g_vance_hair)" />
              <path d="M 64 42 Q 80 30 96 42 Q 88 48 80 48 Q 72 48 64 42 Z" fill="#475569" />
              <!-- Sharp Side Undercut -->
              <path d="M 48 58 L 52 74 L 56 62 Z" fill="#1e293b" />
              <path d="M 112 58 L 108 74 L 104 62 Z" fill="#1e293b" />
            

  <!-- Cybernetic Optical Gear / Specialized Device -->
  
          <!-- Gold Hexagonal Financial Retina Lens (Left Eye) -->
          <polygon points="67,64 74,68 74,78 67,82 60,78 60,68" stroke="#f59e0b" stroke-width="1.4" fill="#f59e0b" fill-opacity="0.18" />
          <line x1="60" y1="73" x2="74" y2="73" stroke="#fef3c7" stroke-width="0.8" stroke-dasharray="2 1" />
          <path d="M 52 70 L 60 72" stroke="#f59e0b" stroke-width="1.2" />
        

  <!-- Holographic Ambient Ring Overlay -->
  <circle cx="80" cy="80" r="74" stroke="url(#g_vance_acc)" stroke-width="1.5" stroke-opacity="0.5" fill="none" />
  
  <!-- Status Scanline Ray -->
  <line x1="20" y1="130" x2="140" y2="130" stroke="#F59E0B" stroke-width="0.6" stroke-opacity="0.3" stroke-dasharray="4 2" />
</svg>`
  },
  {
    id: "lyra",
    name: "Kavya",
    title: "Academic Researcher",
    sector: "Education",
    image: "/assets/assistants/lyra.jpg",
    environment: "Academic Research Library & Computational Hall",
    theme: "#A78BFA",
    secondaryTheme: "#6366f1",
    badgeBg: "rgba(167, 139, 250, 0.15)",
    quote: "Every student trajectory can be redirected when institutional friction is caught early.",
    bio: "Cognitive analytics specialist focused on student retention curves, multi-semester dropout indicators, and equitable resource modeling.",
    specialties: ["Dropout Early Warning", "Engagement Telemetry", "Multi-Cohort Regression"],
    avatarSvg: `<svg class="xr-assistant-avatar" viewBox="0 0 160 160" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="g_lyra_bg" cx="50%" cy="45%" r="65%">
      <stop offset="0%" stop-color="#A78BFA" stop-opacity="0.32" />
      <stop offset="65%" stop-color="#180F14" stop-opacity="0.88" />
      <stop offset="100%" stop-color="#100A0D" stop-opacity="0.98" />
    </radialGradient>
    <linearGradient id="g_lyra_hair" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#818cf8" />
      <stop offset="100%" stop-color="#4338ca" />
    </linearGradient>
    <linearGradient id="g_lyra_eye" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#8b5cf6" />
      <stop offset="100%" stop-color="#100A0D" />
    </linearGradient>
    <linearGradient id="g_lyra_acc" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#A78BFA" />
      <stop offset="100%" stop-color="#FFF1F2" />
    </linearGradient>
    <pattern id="g_lyra_grid" width="10" height="10" patternUnits="userSpaceOnUse">
      <path d="M 10 0 L 0 0 0 10" fill="none" stroke="#A78BFA" stroke-width="0.35" stroke-opacity="0.25" />
    </pattern>
  </defs>

  <!-- Background Base & Cyber Grid -->
  <circle cx="80" cy="80" r="74" fill="url(#g_lyra_bg)" />
  <circle cx="80" cy="80" r="74" fill="url(#g_lyra_grid)" />

  <!-- Outer Holographic Rings -->
  <circle cx="80" cy="80" r="72" stroke="#A78BFA" stroke-width="1.2" stroke-opacity="0.45" stroke-dasharray="8 4" />
  <circle cx="80" cy="80" r="67" stroke="#A78BFA" stroke-width="0.8" stroke-opacity="0.25" />
  <circle cx="80" cy="80" r="76" stroke="#A78BFA" stroke-width="1.5" stroke-opacity="0.3" stroke-dasharray="24 12" />

  <!-- Corner Telemetry Brackets -->
  <path d="M 22 42 L 22 22 L 42 22" stroke="#A78BFA" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 42 L 138 22 L 118 22" stroke="#A78BFA" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 22 118 L 22 138 L 42 138" stroke="#A78BFA" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 118 L 138 138 L 118 138" stroke="#A78BFA" stroke-width="1.5" stroke-opacity="0.7" fill="none" />

  <!-- Character Back Hair -->
  <path d="M 40 56 C 38 100 48 126 60 132 L 100 132 C 112 126 122 100 120 56 C 120 32 102 24 80 24 C 58 24 40 32 40 56 Z" fill="#312e81" />

  <!-- Neck & Base Collar -->
  <path d="M 72 96 L 88 96 L 93 118 L 67 118 Z" fill="#ffd8c2" />
  <path d="M 72 98 L 88 98 L 86 108 L 74 108 Z" fill="#f0be9f" />

  <!-- Shoulders & Uniform -->
  
          <!-- Indigo Modern Academic Blazer with Smart Lapel -->
          <path d="M 38 148 L 48 114 L 68 116 L 80 142 L 92 116 L 112 114 L 122 148 Z" fill="#1e1b4b" />
          <path d="M 68 116 L 80 142 L 92 116 L 88 96 L 72 96 Z" fill="#312e81" />
          <polygon points="72,96 80,118 88,96" fill="#ede9fe" />
          <path d="M 48 114 L 68 116 L 76 148 L 38 148 Z" stroke="#8b5cf6" stroke-width="1.2" stroke-opacity="0.6" fill="#2e1065" />
          <path d="M 112 114 L 92 116 L 84 148 L 122 148 Z" stroke="#8b5cf6" stroke-width="1.2" stroke-opacity="0.6" fill="#2e1065" />
          <circle cx="102" cy="126" r="3" fill="#c4b5fd" />
        

  <!-- Face / Jaw Silhouette -->
  <path d="M 52 64 C 52 86 62 102 80 108 C 98 102 108 86 108 64 C 108 48 98 42 80 42 C 62 42 52 48 52 64 Z" fill="#ffe9dc" />
  
  <!-- Subtle Anime Blush -->
  <ellipse cx="63" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />
  <ellipse cx="97" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />

  <!-- Nose & Mouth -->
  <path d="M 79 84 L 81 87" stroke="#d49a7a" stroke-width="1.2" stroke-linecap="round" />
  <path d="M 76 95 Q 80 97 84 95" stroke="#ba6858" stroke-width="1.4" stroke-linecap="round" fill="none" />

  <!-- Left Eye -->
  <g>
    <path d="M 58 64 Q 67 61 74 65" stroke="#4338ca" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 59 70 Q 67 66 74 71" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="67" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="67" cy="74.5" rx="4.5" ry="5" fill="url(#g_lyra_eye)" />
    <circle cx="67" cy="75" r="2.2" fill="#080c16" />
    <circle cx="65" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="68.5" cy="76" r="0.8" fill="#A78BFA" />
    <path d="M 62 78 Q 67 80 72 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Right Eye -->
  <g>
    <path d="M 86 65 Q 93 61 102 64" stroke="#4338ca" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 86 71 Q 93 66 101 70" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="93" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="93" cy="74.5" rx="4.5" ry="5" fill="url(#g_lyra_eye)" />
    <circle cx="93" cy="75" r="2.2" fill="#080c16" />
    <circle cx="91" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="94.5" cy="76" r="0.8" fill="#A78BFA" />
    <path d="M 88 78 Q 93 80 98 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Front Hair & Bangs -->
  
              <!-- Twin Side Locks & Soft Bangs -->
              <path d="M 44 54 Q 60 38 80 38 Q 100 38 116 54 Q 108 72 106 88 Q 100 62 88 52 Q 72 52 60 62 Q 54 72 44 54 Z" fill="url(#g_lyra_hair)" />
              <path d="M 44 64 L 46 94 Q 48 80 52 70 Z" fill="#4f46e5" />
              <path d="M 116 64 L 114 94 Q 112 80 108 70 Z" fill="#4f46e5" />
              <!-- Cyber Hair Clips -->
              <rect x="44" y="60" width="8" height="3" rx="1" fill="#a78bfa" />
              <rect x="108" y="60" width="8" height="3" rx="1" fill="#a78bfa" />
            

  <!-- Cybernetic Optical Gear / Specialized Device -->
  
          <!-- Holographic Academic Spectacles -->
          <rect x="58" y="68" width="18" height="13" rx="3" stroke="#8b5cf6" stroke-width="1.4" fill="#8b5cf6" fill-opacity="0.12" />
          <rect x="84" y="68" width="18" height="13" rx="3" stroke="#8b5cf6" stroke-width="1.4" fill="#8b5cf6" fill-opacity="0.12" />
          <line x1="76" y1="73" x2="84" y2="73" stroke="#8b5cf6" stroke-width="1.6" />
          <path d="M 58 72 L 50 70 M 102 72 L 110 70" stroke="#a78bfa" stroke-width="1.2" />
        

  <!-- Holographic Ambient Ring Overlay -->
  <circle cx="80" cy="80" r="74" stroke="url(#g_lyra_acc)" stroke-width="1.5" stroke-opacity="0.5" fill="none" />
  
  <!-- Status Scanline Ray -->
  <line x1="20" y1="130" x2="140" y2="130" stroke="#A78BFA" stroke-width="0.6" stroke-opacity="0.3" stroke-dasharray="4 2" />
</svg>`
  },
  {
    id: "kaelen",
    name: "Veer",
    title: "Security Specialist",
    sector: "Cybersecurity",
    image: "/assets/assistants/kaelen.jpg",
    environment: "Security Operations Center (SOC) Threat Intelligence Hub",
    theme: "#F43F5E",
    secondaryTheme: "#ef4444",
    badgeBg: "rgba(244, 63, 94, 0.15)",
    quote: "Perimeter walls will fail; intelligent anomaly detection isolates breach vectors before lateral movement.",
    bio: "Offensive telemetry & cyber defense specialist tracking zero-day network traffic, rogue SSH vectors, and adversarial malware signatures.",
    specialties: ["Intrusion Detection", "Threat Anomaly Scoring", "Adversarial Robustness"],
    avatarSvg: `<svg class="xr-assistant-avatar" viewBox="0 0 160 160" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="g_kaelen_bg" cx="50%" cy="45%" r="65%">
      <stop offset="0%" stop-color="#F43F5E" stop-opacity="0.32" />
      <stop offset="65%" stop-color="#180F14" stop-opacity="0.88" />
      <stop offset="100%" stop-color="#100A0D" stop-opacity="0.98" />
    </radialGradient>
    <linearGradient id="g_kaelen_hair" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#dc2626" />
      <stop offset="100%" stop-color="#09090b" />
    </linearGradient>
    <linearGradient id="g_kaelen_eye" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#f43f5e" />
      <stop offset="100%" stop-color="#100A0D" />
    </linearGradient>
    <linearGradient id="g_kaelen_acc" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F43F5E" />
      <stop offset="100%" stop-color="#FFF1F2" />
    </linearGradient>
    <pattern id="g_kaelen_grid" width="10" height="10" patternUnits="userSpaceOnUse">
      <path d="M 10 0 L 0 0 0 10" fill="none" stroke="#F43F5E" stroke-width="0.35" stroke-opacity="0.25" />
    </pattern>
  </defs>

  <!-- Background Base & Cyber Grid -->
  <circle cx="80" cy="80" r="74" fill="url(#g_kaelen_bg)" />
  <circle cx="80" cy="80" r="74" fill="url(#g_kaelen_grid)" />

  <!-- Outer Holographic Rings -->
  <circle cx="80" cy="80" r="72" stroke="#F43F5E" stroke-width="1.2" stroke-opacity="0.45" stroke-dasharray="8 4" />
  <circle cx="80" cy="80" r="67" stroke="#F43F5E" stroke-width="0.8" stroke-opacity="0.25" />
  <circle cx="80" cy="80" r="76" stroke="#F43F5E" stroke-width="1.5" stroke-opacity="0.3" stroke-dasharray="24 12" />

  <!-- Corner Telemetry Brackets -->
  <path d="M 22 42 L 22 22 L 42 22" stroke="#F43F5E" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 42 L 138 22 L 118 22" stroke="#F43F5E" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 22 118 L 22 138 L 42 138" stroke="#F43F5E" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 118 L 138 138 L 118 138" stroke="#F43F5E" stroke-width="1.5" stroke-opacity="0.7" fill="none" />

  <!-- Character Back Hair -->
  <path d="M 44 54 C 40 88 50 114 62 118 L 98 118 C 110 114 120 88 116 54 C 116 32 100 24 80 24 C 60 24 44 32 44 54 Z" fill="#09090b" />

  <!-- Neck & Base Collar -->
  <path d="M 72 96 L 88 96 L 93 118 L 67 118 Z" fill="#ffd8c2" />
  <path d="M 72 98 L 88 98 L 86 108 L 74 108 Z" fill="#f0be9f" />

  <!-- Shoulders & Uniform -->
  
          <!-- Tactical Armor Mesh with Crimson Fiber Optics -->
          <path d="M 38 148 L 48 114 L 68 116 L 80 148 L 92 116 L 112 114 L 122 148 Z" fill="#18181b" />
          <path d="M 68 116 L 80 148 L 92 116 L 88 96 L 72 96 Z" fill="#09090b" />
          <!-- Carbon Collar Plates -->
          <polygon points="68,100 76,118 64,116" fill="#27272a" />
          <polygon points="92,100 84,118 96,116" fill="#27272a" />
          <!-- Red LED Fiber Optic Trim -->
          <line x1="42" y1="126" x2="68" y2="120" stroke="#f43f5e" stroke-width="1.8" />
          <line x1="118" y1="126" x2="92" y2="120" stroke="#f43f5e" stroke-width="1.8" />
          <circle cx="80" cy="132" r="3" fill="#f43f5e" />
        

  <!-- Face / Jaw Silhouette -->
  <path d="M 52 64 C 52 86 62 102 80 108 C 98 102 108 86 108 64 C 108 48 98 42 80 42 C 62 42 52 48 52 64 Z" fill="#ffe9dc" />
  
  <!-- Subtle Anime Blush -->
  <ellipse cx="63" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />
  <ellipse cx="97" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />

  <!-- Nose & Mouth -->
  <path d="M 79 84 L 81 87" stroke="#d49a7a" stroke-width="1.2" stroke-linecap="round" />
  <path d="M 76 95 Q 80 97 84 95" stroke="#ba6858" stroke-width="1.4" stroke-linecap="round" fill="none" />

  <!-- Left Eye -->
  <g>
    <path d="M 58 64 Q 67 61 74 65" stroke="#09090b" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 59 70 Q 67 66 74 71" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="67" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="67" cy="74.5" rx="4.5" ry="5" fill="url(#g_kaelen_eye)" />
    <circle cx="67" cy="75" r="2.2" fill="#080c16" />
    <circle cx="65" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="68.5" cy="76" r="0.8" fill="#F43F5E" />
    <path d="M 62 78 Q 67 80 72 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Right Eye -->
  <g>
    <path d="M 86 65 Q 93 61 102 64" stroke="#09090b" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 86 71 Q 93 66 101 70" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="93" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="93" cy="74.5" rx="4.5" ry="5" fill="url(#g_kaelen_eye)" />
    <circle cx="93" cy="75" r="2.2" fill="#080c16" />
    <circle cx="91" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="94.5" cy="76" r="0.8" fill="#F43F5E" />
    <path d="M 88 78 Q 93 80 98 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Front Hair & Bangs -->
  
              <!-- Edgy Asymmetric Bangs with Crimson Streak -->
              <path d="M 46 54 Q 64 36 80 34 Q 98 36 114 54 Q 104 68 88 78 Q 80 54 66 50 Q 56 52 46 54 Z" fill="#18181b" />
              <path d="M 52 50 Q 72 38 86 58 Q 78 72 68 76 Q 60 62 52 50 Z" fill="url(#g_kaelen_hair)" />
              <path d="M 98 48 L 106 68 L 112 56 Z" fill="#ef4444" />
            

  <!-- Cybernetic Optical Gear / Specialized Device -->
  
          <!-- Tactical Red Targeting Visor with Grid Reticle -->
          <path d="M 52 68 L 108 68 L 104 76 L 56 76 Z" fill="#ef4444" fill-opacity="0.3" stroke="#f43f5e" stroke-width="1.4" />
          <circle cx="93" cy="72" r="5" stroke="#ffffff" stroke-width="0.8" fill="none" />
          <line x1="88" y1="72" x2="98" y2="72" stroke="#ffffff" stroke-width="0.8" />
          <line x1="93" y1="67" x2="93" y2="77" stroke="#ffffff" stroke-width="0.8" />
        

  <!-- Holographic Ambient Ring Overlay -->
  <circle cx="80" cy="80" r="74" stroke="url(#g_kaelen_acc)" stroke-width="1.5" stroke-opacity="0.5" fill="none" />
  
  <!-- Status Scanline Ray -->
  <line x1="20" y1="130" x2="140" y2="130" stroke="#F43F5E" stroke-width="0.6" stroke-opacity="0.3" stroke-dasharray="4 2" />
</svg>`
  },
  {
    id: "eira",
    name: "Dhara",
    title: "Environmental Scientist",
    sector: "Environment & Climate",
    image: "/assets/assistants/eira.jpg",
    environment: "Atmospheric Monitoring & Global Climate Observatory",
    theme: "#10B981",
    secondaryTheme: "#14b8a6",
    badgeBg: "rgba(16, 185, 129, 0.15)",
    quote: "The atmosphere never lies. Sensor telemetry exposes microclimate degradation before visible impact.",
    bio: "Atmospheric modeling researcher tracking urban particulate matter (PM2.5), Air Quality Indices (AQI), and carbon dispersion vectors.",
    specialties: ["AQI Hazard Regression", "Particulate Dispersion", "Ecological Exposure Index"],
    avatarSvg: `<svg class="xr-assistant-avatar" viewBox="0 0 160 160" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="g_eira_bg" cx="50%" cy="45%" r="65%">
      <stop offset="0%" stop-color="#10B981" stop-opacity="0.32" />
      <stop offset="65%" stop-color="#180F14" stop-opacity="0.88" />
      <stop offset="100%" stop-color="#100A0D" stop-opacity="0.98" />
    </radialGradient>
    <linearGradient id="g_eira_hair" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#f1f5f9" />
      <stop offset="100%" stop-color="#94a3b8" />
    </linearGradient>
    <linearGradient id="g_eira_eye" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#10b981" />
      <stop offset="100%" stop-color="#100A0D" />
    </linearGradient>
    <linearGradient id="g_eira_acc" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#10B981" />
      <stop offset="100%" stop-color="#FFF1F2" />
    </linearGradient>
    <pattern id="g_eira_grid" width="10" height="10" patternUnits="userSpaceOnUse">
      <path d="M 10 0 L 0 0 0 10" fill="none" stroke="#10B981" stroke-width="0.35" stroke-opacity="0.25" />
    </pattern>
  </defs>

  <!-- Background Base & Cyber Grid -->
  <circle cx="80" cy="80" r="74" fill="url(#g_eira_bg)" />
  <circle cx="80" cy="80" r="74" fill="url(#g_eira_grid)" />

  <!-- Outer Holographic Rings -->
  <circle cx="80" cy="80" r="72" stroke="#10B981" stroke-width="1.2" stroke-opacity="0.45" stroke-dasharray="8 4" />
  <circle cx="80" cy="80" r="67" stroke="#10B981" stroke-width="0.8" stroke-opacity="0.25" />
  <circle cx="80" cy="80" r="76" stroke="#10B981" stroke-width="1.5" stroke-opacity="0.3" stroke-dasharray="24 12" />

  <!-- Corner Telemetry Brackets -->
  <path d="M 22 42 L 22 22 L 42 22" stroke="#10B981" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 42 L 138 22 L 118 22" stroke="#10B981" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 22 118 L 22 138 L 42 138" stroke="#10B981" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 118 L 138 138 L 118 138" stroke="#10B981" stroke-width="1.5" stroke-opacity="0.7" fill="none" />

  <!-- Character Back Hair -->
  <path d="M 38 56 C 36 94 44 122 56 128 L 104 128 C 116 122 124 94 122 56 C 122 30 102 22 80 22 C 58 22 38 30 38 56 Z" fill="#64748b" />

  <!-- Neck & Base Collar -->
  <path d="M 72 96 L 88 96 L 93 118 L 67 118 Z" fill="#ffd8c2" />
  <path d="M 72 98 L 88 98 L 86 108 L 74 108 Z" fill="#f0be9f" />

  <!-- Shoulders & Uniform -->
  
          <!-- Meteorological Alpine Research Fleece with Teal Trim -->
          <path d="M 38 148 L 48 114 L 68 116 L 80 148 L 92 116 L 112 114 L 122 148 Z" fill="#064e3b" />
          <path d="M 68 116 L 80 148 L 92 116 L 88 96 L 72 96 Z" fill="#022c22" />
          <polygon points="72,96 80,120 74,122 68,104" fill="#10b981" />
          <polygon points="88,96 80,120 86,122 92,104" fill="#10b981" />
          <path d="M 44 130 L 68 126" stroke="#2dd4bf" stroke-width="1.5" />
          <path d="M 116 130 L 92 126" stroke="#2dd4bf" stroke-width="1.5" />
          <circle cx="58" cy="132" r="3" fill="#34d399" />
        

  <!-- Face / Jaw Silhouette -->
  <path d="M 52 64 C 52 86 62 102 80 108 C 98 102 108 86 108 64 C 108 48 98 42 80 42 C 62 42 52 48 52 64 Z" fill="#ffe9dc" />
  
  <!-- Subtle Anime Blush -->
  <ellipse cx="63" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />
  <ellipse cx="97" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />

  <!-- Nose & Mouth -->
  <path d="M 79 84 L 81 87" stroke="#d49a7a" stroke-width="1.2" stroke-linecap="round" />
  <path d="M 76 95 Q 80 97 84 95" stroke="#ba6858" stroke-width="1.4" stroke-linecap="round" fill="none" />

  <!-- Left Eye -->
  <g>
    <path d="M 58 64 Q 67 61 74 65" stroke="#94a3b8" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 59 70 Q 67 66 74 71" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="67" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="67" cy="74.5" rx="4.5" ry="5" fill="url(#g_eira_eye)" />
    <circle cx="67" cy="75" r="2.2" fill="#080c16" />
    <circle cx="65" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="68.5" cy="76" r="0.8" fill="#10B981" />
    <path d="M 62 78 Q 67 80 72 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Right Eye -->
  <g>
    <path d="M 86 65 Q 93 61 102 64" stroke="#94a3b8" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 86 71 Q 93 66 101 70" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="93" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="93" cy="74.5" rx="4.5" ry="5" fill="url(#g_eira_eye)" />
    <circle cx="93" cy="75" r="2.2" fill="#080c16" />
    <circle cx="91" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="94.5" cy="76" r="0.8" fill="#10B981" />
    <path d="M 88 78 Q 93 80 98 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Front Hair & Bangs -->
  
              <!-- Flowing Platinum Blonde Hair -->
              <path d="M 44 54 Q 60 36 80 36 Q 100 36 116 54 Q 106 66 102 78 Q 96 54 84 52 Q 74 54 62 68 Q 54 66 44 54 Z" fill="url(#g_eira_hair)" />
              <path d="M 72 38 Q 80 28 88 38 Q 82 52 80 58 Q 78 52 72 38 Z" fill="#e2e8f0" />
              <path d="M 42 66 Q 38 88 46 102 Q 50 86 52 74 Z" fill="url(#g_eira_hair)" />
              <path d="M 118 66 Q 122 88 114 102 Q 110 86 108 74 Z" fill="url(#g_eira_hair)" />
            

  <!-- Cybernetic Optical Gear / Specialized Device -->
  
          <!-- Teal Environmental Sensor Headset with Boom Mic -->
          <path d="M 48 54 Q 80 28 112 54" stroke="#10b981" stroke-width="2.5" fill="none" />
          <rect x="42" y="62" width="7" height="14" rx="3" fill="#10b981" />
          <rect x="111" y="62" width="7" height="14" rx="3" fill="#10b981" />
          <path d="M 46 76 Q 48 94 66 94" stroke="#2dd4bf" stroke-width="1.4" fill="none" />
          <circle cx="68" cy="94" r="2.2" fill="#2dd4bf" />
        

  <!-- Holographic Ambient Ring Overlay -->
  <circle cx="80" cy="80" r="74" stroke="url(#g_eira_acc)" stroke-width="1.5" stroke-opacity="0.5" fill="none" />
  
  <!-- Status Scanline Ray -->
  <line x1="20" y1="130" x2="140" y2="130" stroke="#10B981" stroke-width="0.6" stroke-opacity="0.3" stroke-dasharray="4 2" />
</svg>`
  },
  {
    id: "ren",
    name: "Vikram",
    title: "Industrial Engineer",
    sector: "Manufacturing & Industry",
    image: "/assets/assistants/ren.jpg",
    environment: "Smart Robotics Manufacturing & Assembly Plant",
    theme: "#F97316",
    secondaryTheme: "#eab308",
    badgeBg: "rgba(249, 115, 22, 0.15)",
    quote: "Sensors don't just measure RPM; they forecast mechanical fatigue cycles before tool failure.",
    bio: "Industrial IoT & predictive maintenance specialist analyzing CNC vibration spectra, thermal runaway early warning, and equipment MTBF.",
    specialties: ["Predictive Maintenance", "CNC Vibration Telemetry", "Thermal Failure Cycles"],
    avatarSvg: `<svg class="xr-assistant-avatar" viewBox="0 0 160 160" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="g_ren_bg" cx="50%" cy="45%" r="65%">
      <stop offset="0%" stop-color="#F97316" stop-opacity="0.32" />
      <stop offset="65%" stop-color="#180F14" stop-opacity="0.88" />
      <stop offset="100%" stop-color="#100A0D" stop-opacity="0.98" />
    </radialGradient>
    <linearGradient id="g_ren_hair" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#f97316" />
      <stop offset="100%" stop-color="#7c2d12" />
    </linearGradient>
    <linearGradient id="g_ren_eye" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#f97316" />
      <stop offset="100%" stop-color="#100A0D" />
    </linearGradient>
    <linearGradient id="g_ren_acc" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F97316" />
      <stop offset="100%" stop-color="#FFF1F2" />
    </linearGradient>
    <pattern id="g_ren_grid" width="10" height="10" patternUnits="userSpaceOnUse">
      <path d="M 10 0 L 0 0 0 10" fill="none" stroke="#F97316" stroke-width="0.35" stroke-opacity="0.25" />
    </pattern>
  </defs>

  <!-- Background Base & Cyber Grid -->
  <circle cx="80" cy="80" r="74" fill="url(#g_ren_bg)" />
  <circle cx="80" cy="80" r="74" fill="url(#g_ren_grid)" />

  <!-- Outer Holographic Rings -->
  <circle cx="80" cy="80" r="72" stroke="#F97316" stroke-width="1.2" stroke-opacity="0.45" stroke-dasharray="8 4" />
  <circle cx="80" cy="80" r="67" stroke="#F97316" stroke-width="0.8" stroke-opacity="0.25" />
  <circle cx="80" cy="80" r="76" stroke="#F97316" stroke-width="1.5" stroke-opacity="0.3" stroke-dasharray="24 12" />

  <!-- Corner Telemetry Brackets -->
  <path d="M 22 42 L 22 22 L 42 22" stroke="#F97316" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 42 L 138 22 L 118 22" stroke="#F97316" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 22 118 L 22 138 L 42 138" stroke="#F97316" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 118 L 138 138 L 118 138" stroke="#F97316" stroke-width="1.5" stroke-opacity="0.7" fill="none" />

  <!-- Character Back Hair -->
  <path d="M 46 56 C 44 88 52 110 64 116 L 96 116 C 108 110 116 88 114 56 C 114 34 100 24 80 24 C 60 24 46 34 46 56 Z" fill="#431407" />

  <!-- Neck & Base Collar -->
  <path d="M 72 96 L 88 96 L 93 118 L 67 118 Z" fill="#ffd8c2" />
  <path d="M 72 98 L 88 98 L 86 108 L 74 108 Z" fill="#f0be9f" />

  <!-- Shoulders & Uniform -->
  
          <!-- Reinforced Carbon Jumpsuit with Hazard Chevron -->
          <path d="M 38 148 L 48 114 L 68 116 L 80 148 L 92 116 L 112 114 L 122 148 Z" fill="#292524" />
          <path d="M 68 116 L 80 148 L 92 116 L 88 96 L 72 96 Z" fill="#1c1917" />
          <!-- Heavy Duty Shoulder Armor Plates -->
          <polygon points="38,136 48,114 62,118 52,142" fill="#44403c" stroke="#f97316" stroke-width="1" />
          <polygon points="122,136 112,114 98,118 108,142" fill="#44403c" stroke="#f97316" stroke-width="1" />
          <!-- Hazard Yellow/Orange Stripe -->
          <line x1="72" y1="126" x2="88" y2="126" stroke="#f59e0b" stroke-width="2.5" />
        

  <!-- Face / Jaw Silhouette -->
  <path d="M 52 64 C 52 86 62 102 80 108 C 98 102 108 86 108 64 C 108 48 98 42 80 42 C 62 42 52 48 52 64 Z" fill="#ffe9dc" />
  
  <!-- Subtle Anime Blush -->
  <ellipse cx="63" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />
  <ellipse cx="97" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />

  <!-- Nose & Mouth -->
  <path d="M 79 84 L 81 87" stroke="#d49a7a" stroke-width="1.2" stroke-linecap="round" />
  <path d="M 76 95 Q 80 97 84 95" stroke="#ba6858" stroke-width="1.4" stroke-linecap="round" fill="none" />

  <!-- Left Eye -->
  <g>
    <path d="M 58 64 Q 67 61 74 65" stroke="#7c2d12" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 59 70 Q 67 66 74 71" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="67" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="67" cy="74.5" rx="4.5" ry="5" fill="url(#g_ren_eye)" />
    <circle cx="67" cy="75" r="2.2" fill="#080c16" />
    <circle cx="65" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="68.5" cy="76" r="0.8" fill="#F97316" />
    <path d="M 62 78 Q 67 80 72 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Right Eye -->
  <g>
    <path d="M 86 65 Q 93 61 102 64" stroke="#7c2d12" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 86 71 Q 93 66 101 70" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="93" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="93" cy="74.5" rx="4.5" ry="5" fill="url(#g_ren_eye)" />
    <circle cx="93" cy="75" r="2.2" fill="#080c16" />
    <circle cx="91" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="94.5" cy="76" r="0.8" fill="#F97316" />
    <path d="M 88 78 Q 93 80 98 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Front Hair & Bangs -->
  
              <!-- Spiky Auburn Industrial Style -->
              <path d="M 48 56 Q 66 38 80 36 Q 96 38 112 56 Q 104 44 94 42 Q 80 42 66 44 Q 56 46 48 56 Z" fill="url(#g_ren_hair)" />
              <polygon points="56,44 64,28 72,40" fill="url(#g_ren_hair)" />
              <polygon points="70,38 80,24 90,38" fill="url(#g_ren_hair)" />
              <polygon points="88,40 96,28 104,44" fill="url(#g_ren_hair)" />
            

  <!-- Cybernetic Optical Gear / Specialized Device -->
  
          <!-- Industrial Augmented Reality Monocle (Right Eye) -->
          <circle cx="93" cy="74" r="8.5" stroke="#f97316" stroke-width="1.8" fill="#f97316" fill-opacity="0.18" />
          <rect x="88" y="69" width="10" height="10" stroke="#facc15" stroke-width="0.8" fill="none" />
          <path d="M 101 74 L 111 72" stroke="#f97316" stroke-width="1.4" />
        

  <!-- Holographic Ambient Ring Overlay -->
  <circle cx="80" cy="80" r="74" stroke="url(#g_ren_acc)" stroke-width="1.5" stroke-opacity="0.5" fill="none" />
  
  <!-- Status Scanline Ray -->
  <line x1="20" y1="130" x2="140" y2="130" stroke="#F97316" stroke-width="0.6" stroke-opacity="0.3" stroke-dasharray="4 2" />
</svg>`
  },
  {
    id: "hana",
    name: "Meera",
    title: "Agricultural Scientist",
    sector: "Agriculture",
    image: "/assets/assistants/hana.jpg",
    environment: "Agritech Smart Greenhouse & Precision Farmland",
    theme: "#84CC16",
    secondaryTheme: "#84cc16",
    badgeBg: "rgba(132, 204, 22, 0.15)",
    quote: "Precision agronomy balances soil biochemistry with predictive seasonal modeling.",
    bio: "Agrigenomic researcher specializing in soil nitrogen-phosphorus curves, drought stress classification, and seasonal crop yields.",
    specialties: ["Crop Yield Regression", "Soil Nitrogen Telemetry", "Drought Stress Modeling"],
    avatarSvg: `<svg class="xr-assistant-avatar" viewBox="0 0 160 160" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="g_hana_bg" cx="50%" cy="45%" r="65%">
      <stop offset="0%" stop-color="#84CC16" stop-opacity="0.32" />
      <stop offset="65%" stop-color="#180F14" stop-opacity="0.88" />
      <stop offset="100%" stop-color="#100A0D" stop-opacity="0.98" />
    </radialGradient>
    <linearGradient id="g_hana_hair" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#4ade80" />
      <stop offset="100%" stop-color="#14532d" />
    </linearGradient>
    <linearGradient id="g_hana_eye" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#22c55e" />
      <stop offset="100%" stop-color="#100A0D" />
    </linearGradient>
    <linearGradient id="g_hana_acc" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#84CC16" />
      <stop offset="100%" stop-color="#FFF1F2" />
    </linearGradient>
    <pattern id="g_hana_grid" width="10" height="10" patternUnits="userSpaceOnUse">
      <path d="M 10 0 L 0 0 0 10" fill="none" stroke="#84CC16" stroke-width="0.35" stroke-opacity="0.25" />
    </pattern>
  </defs>

  <!-- Background Base & Cyber Grid -->
  <circle cx="80" cy="80" r="74" fill="url(#g_hana_bg)" />
  <circle cx="80" cy="80" r="74" fill="url(#g_hana_grid)" />

  <!-- Outer Holographic Rings -->
  <circle cx="80" cy="80" r="72" stroke="#84CC16" stroke-width="1.2" stroke-opacity="0.45" stroke-dasharray="8 4" />
  <circle cx="80" cy="80" r="67" stroke="#84CC16" stroke-width="0.8" stroke-opacity="0.25" />
  <circle cx="80" cy="80" r="76" stroke="#84CC16" stroke-width="1.5" stroke-opacity="0.3" stroke-dasharray="24 12" />

  <!-- Corner Telemetry Brackets -->
  <path d="M 22 42 L 22 22 L 42 22" stroke="#84CC16" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 42 L 138 22 L 118 22" stroke="#84CC16" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 22 118 L 22 138 L 42 138" stroke="#84CC16" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 118 L 138 138 L 118 138" stroke="#84CC16" stroke-width="1.5" stroke-opacity="0.7" fill="none" />

  <!-- Character Back Hair -->
  <path d="M 40 56 C 36 96 46 124 58 130 L 102 130 C 114 124 124 96 120 56 C 120 30 102 22 80 22 C 58 22 40 30 40 56 Z" fill="#14532d" />

  <!-- Neck & Base Collar -->
  <path d="M 72 96 L 88 96 L 93 118 L 67 118 Z" fill="#ffd8c2" />
  <path d="M 72 98 L 88 98 L 86 108 L 74 108 Z" fill="#f0be9f" />

  <!-- Shoulders & Uniform -->
  
          <!-- Agronomist Field Coat with Leaf Emblems -->
          <path d="M 38 148 L 48 114 L 68 116 L 80 148 L 92 116 L 112 114 L 122 148 Z" fill="#14532d" />
          <path d="M 68 116 L 80 148 L 92 116 L 88 96 L 72 96 Z" fill="#052e16" />
          <polygon points="72,96 80,118 74,120 68,102" fill="#86efac" />
          <polygon points="88,96 80,118 86,120 92,102" fill="#86efac" />
          <!-- Botanical Leaf Telemetry Badge -->
          <path d="M 58 128 C 55 124 61 122 63 126 C 65 130 59 132 58 128 Z" fill="#84cc16" />
        

  <!-- Face / Jaw Silhouette -->
  <path d="M 52 64 C 52 86 62 102 80 108 C 98 102 108 86 108 64 C 108 48 98 42 80 42 C 62 42 52 48 52 64 Z" fill="#ffe9dc" />
  
  <!-- Subtle Anime Blush -->
  <ellipse cx="63" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />
  <ellipse cx="97" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />

  <!-- Nose & Mouth -->
  <path d="M 79 84 L 81 87" stroke="#d49a7a" stroke-width="1.2" stroke-linecap="round" />
  <path d="M 76 95 Q 80 97 84 95" stroke="#ba6858" stroke-width="1.4" stroke-linecap="round" fill="none" />

  <!-- Left Eye -->
  <g>
    <path d="M 58 64 Q 67 61 74 65" stroke="#14532d" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 59 70 Q 67 66 74 71" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="67" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="67" cy="74.5" rx="4.5" ry="5" fill="url(#g_hana_eye)" />
    <circle cx="67" cy="75" r="2.2" fill="#080c16" />
    <circle cx="65" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="68.5" cy="76" r="0.8" fill="#84CC16" />
    <path d="M 62 78 Q 67 80 72 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Right Eye -->
  <g>
    <path d="M 86 65 Q 93 61 102 64" stroke="#14532d" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 86 71 Q 93 66 101 70" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="93" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="93" cy="74.5" rx="4.5" ry="5" fill="url(#g_hana_eye)" />
    <circle cx="93" cy="75" r="2.2" fill="#080c16" />
    <circle cx="91" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="94.5" cy="76" r="0.8" fill="#84CC16" />
    <path d="M 88 78 Q 93 80 98 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Front Hair & Bangs -->
  
              <!-- Soft Emerald Hair with Side Ponytail -->
              <path d="M 44 54 Q 60 38 80 38 Q 100 38 116 54 Q 106 68 100 78 Q 96 54 84 52 Q 74 54 62 68 Q 54 68 44 54 Z" fill="url(#g_hana_hair)" />
              <!-- Side Ponytail with Botanical Band -->
              <circle cx="118" cy="62" r="4" fill="#84cc16" />
              <path d="M 118 64 Q 130 84 126 104 Q 120 90 116 78 Z" fill="url(#g_hana_hair)" />
            

  <!-- Cybernetic Optical Gear / Specialized Device -->
  
          <!-- Bio-Botanical Holographic Leaf Scanner Earring -->
          <path d="M 48 76 C 44 72 44 80 48 84 C 52 80 52 72 48 76 Z" stroke="#22c55e" stroke-width="1.2" fill="#4ade80" fill-opacity="0.3" />
          <line x1="50" y1="80" x2="58" y2="80" stroke="#86efac" stroke-width="0.8" />
        

  <!-- Holographic Ambient Ring Overlay -->
  <circle cx="80" cy="80" r="74" stroke="url(#g_hana_acc)" stroke-width="1.5" stroke-opacity="0.5" fill="none" />
  
  <!-- Status Scanline Ray -->
  <line x1="20" y1="130" x2="140" y2="130" stroke="#84CC16" stroke-width="0.6" stroke-opacity="0.3" stroke-dasharray="4 2" />
</svg>`
  },
  {
    id: "axel",
    name: "Aditya",
    title: "Logistics Specialist",
    sector: "Transportation & Logistics",
    image: "/assets/assistants/axel.jpg",
    environment: "Intermodal Freight & Multi-Hub Logistics Command",
    theme: "#38BDF8",
    secondaryTheme: "#0284c7",
    badgeBg: "rgba(56, 189, 248, 0.15)",
    quote: "Bottlenecks propagate exponentially across logistics networks. Dynamic rerouting prevents gridlock.",
    bio: "Autonomous fleet & intermodal supply chain specialist analyzing port dwell times, freight delays, and cold-chain temperature deviations.",
    specialties: ["Freight Delay Risk", "Port Bottleneck Modeling", "Route Optimization Telemetry"],
    avatarSvg: `<svg class="xr-assistant-avatar" viewBox="0 0 160 160" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="g_axel_bg" cx="50%" cy="45%" r="65%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.32" />
      <stop offset="65%" stop-color="#180F14" stop-opacity="0.88" />
      <stop offset="100%" stop-color="#100A0D" stop-opacity="0.98" />
    </radialGradient>
    <linearGradient id="g_axel_hair" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#38bdf8" />
      <stop offset="100%" stop-color="#1e3a8a" />
    </linearGradient>
    <linearGradient id="g_axel_eye" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#38bdf8" />
      <stop offset="100%" stop-color="#100A0D" />
    </linearGradient>
    <linearGradient id="g_axel_acc" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#38BDF8" />
      <stop offset="100%" stop-color="#FFF1F2" />
    </linearGradient>
    <pattern id="g_axel_grid" width="10" height="10" patternUnits="userSpaceOnUse">
      <path d="M 10 0 L 0 0 0 10" fill="none" stroke="#38BDF8" stroke-width="0.35" stroke-opacity="0.25" />
    </pattern>
  </defs>

  <!-- Background Base & Cyber Grid -->
  <circle cx="80" cy="80" r="74" fill="url(#g_axel_bg)" />
  <circle cx="80" cy="80" r="74" fill="url(#g_axel_grid)" />

  <!-- Outer Holographic Rings -->
  <circle cx="80" cy="80" r="72" stroke="#38BDF8" stroke-width="1.2" stroke-opacity="0.45" stroke-dasharray="8 4" />
  <circle cx="80" cy="80" r="67" stroke="#38BDF8" stroke-width="0.8" stroke-opacity="0.25" />
  <circle cx="80" cy="80" r="76" stroke="#38BDF8" stroke-width="1.5" stroke-opacity="0.3" stroke-dasharray="24 12" />

  <!-- Corner Telemetry Brackets -->
  <path d="M 22 42 L 22 22 L 42 22" stroke="#38BDF8" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 42 L 138 22 L 118 22" stroke="#38BDF8" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 22 118 L 22 138 L 42 138" stroke="#38BDF8" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 118 L 138 138 L 118 138" stroke="#38BDF8" stroke-width="1.5" stroke-opacity="0.7" fill="none" />

  <!-- Character Back Hair -->
  <path d="M 44 56 C 42 88 52 112 64 116 L 96 116 C 108 112 118 88 116 56 C 116 32 100 24 80 24 C 60 24 44 32 44 56 Z" fill="#172554" />

  <!-- Neck & Base Collar -->
  <path d="M 72 96 L 88 96 L 93 118 L 67 118 Z" fill="#ffd8c2" />
  <path d="M 72 98 L 88 98 L 86 108 L 74 108 Z" fill="#f0be9f" />

  <!-- Shoulders & Uniform -->
  
          <!-- High-Visibility Flight Jacket with Reflector Strips -->
          <path d="M 38 148 L 48 114 L 68 116 L 80 148 L 92 116 L 112 114 L 122 148 Z" fill="#0f172a" />
          <path d="M 68 116 L 80 148 L 92 116 L 88 96 L 72 96 Z" fill="#1e293b" />
          <!-- Electric Sky-Blue Reflector Bands -->
          <line x1="40" y1="132" x2="68" y2="124" stroke="#38bdf8" stroke-width="2.2" />
          <line x1="120" y1="132" x2="92" y2="124" stroke="#38bdf8" stroke-width="2.2" />
          <circle cx="80" cy="132" r="3.5" fill="#38bdf8" />
        

  <!-- Face / Jaw Silhouette -->
  <path d="M 52 64 C 52 86 62 102 80 108 C 98 102 108 86 108 64 C 108 48 98 42 80 42 C 62 42 52 48 52 64 Z" fill="#ffe9dc" />
  
  <!-- Subtle Anime Blush -->
  <ellipse cx="63" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />
  <ellipse cx="97" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />

  <!-- Nose & Mouth -->
  <path d="M 79 84 L 81 87" stroke="#d49a7a" stroke-width="1.2" stroke-linecap="round" />
  <path d="M 76 95 Q 80 97 84 95" stroke="#ba6858" stroke-width="1.4" stroke-linecap="round" fill="none" />

  <!-- Left Eye -->
  <g>
    <path d="M 58 64 Q 67 61 74 65" stroke="#1e3a8a" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 59 70 Q 67 66 74 71" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="67" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="67" cy="74.5" rx="4.5" ry="5" fill="url(#g_axel_eye)" />
    <circle cx="67" cy="75" r="2.2" fill="#080c16" />
    <circle cx="65" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="68.5" cy="76" r="0.8" fill="#38BDF8" />
    <path d="M 62 78 Q 67 80 72 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Right Eye -->
  <g>
    <path d="M 86 65 Q 93 61 102 64" stroke="#1e3a8a" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 86 71 Q 93 66 101 70" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="93" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="93" cy="74.5" rx="4.5" ry="5" fill="url(#g_axel_eye)" />
    <circle cx="93" cy="75" r="2.2" fill="#080c16" />
    <circle cx="91" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="94.5" cy="76" r="0.8" fill="#38BDF8" />
    <path d="M 88 78 Q 93 80 98 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Front Hair & Bangs -->
  
              <!-- Dynamic Wind-Swept Navy Spikes -->
              <path d="M 46 54 Q 64 36 80 34 Q 98 36 114 54 Q 104 46 92 44 Q 80 44 68 46 Q 56 48 46 54 Z" fill="url(#g_axel_hair)" />
              <polygon points="58,40 50,26 66,36" fill="url(#g_axel_hair)" />
              <polygon points="76,34 78,20 88,34" fill="url(#g_axel_hair)" />
              <polygon points="94,36 106,24 104,40" fill="url(#g_axel_hair)" />
            

  <!-- Cybernetic Optical Gear / Specialized Device -->
  
          <!-- Aerodynamic Aviator Heads-Up Display Eyepiece -->
          <path d="M 56 68 L 78 68 L 76 77 L 58 77 Z" fill="#38bdf8" fill-opacity="0.25" stroke="#38bdf8" stroke-width="1.4" />
          <line x1="60" y1="72" x2="74" y2="72" stroke="#ffffff" stroke-width="0.8" />
          <path d="M 56 72 L 48 70" stroke="#0284c7" stroke-width="1.4" />
        

  <!-- Holographic Ambient Ring Overlay -->
  <circle cx="80" cy="80" r="74" stroke="url(#g_axel_acc)" stroke-width="1.5" stroke-opacity="0.5" fill="none" />
  
  <!-- Status Scanline Ray -->
  <line x1="20" y1="130" x2="140" y2="130" stroke="#38BDF8" stroke-width="0.6" stroke-opacity="0.3" stroke-dasharray="4 2" />
</svg>`
  },
  {
    id: "nova",
    name: "Ishani",
    title: "Energy Engineer",
    sector: "Energy",
    image: "/assets/assistants/nova.jpg",
    environment: "Regional Power Grid & Renewable Energy Dispatch Control",
    theme: "#EAB308",
    secondaryTheme: "#06b6d4",
    badgeBg: "rgba(234, 179, 8, 0.15)",
    quote: "Grid equilibrium is a continuous balancing act between intermittent renewables and instantaneous load.",
    bio: "Smart grid stability engineer modeling regional peak load demands (MW), frequency deviations, and substation transformer degradation.",
    specialties: ["Peak Load Forecasting (MW)", "Grid Stability Margins", "Substation Telemetry"],
    avatarSvg: `<svg class="xr-assistant-avatar" viewBox="0 0 160 160" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="g_nova_bg" cx="50%" cy="45%" r="65%">
      <stop offset="0%" stop-color="#EAB308" stop-opacity="0.32" />
      <stop offset="65%" stop-color="#180F14" stop-opacity="0.88" />
      <stop offset="100%" stop-color="#100A0D" stop-opacity="0.98" />
    </radialGradient>
    <linearGradient id="g_nova_hair" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#fef08a" />
      <stop offset="100%" stop-color="#a16207" />
    </linearGradient>
    <linearGradient id="g_nova_eye" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#eab308" />
      <stop offset="100%" stop-color="#100A0D" />
    </linearGradient>
    <linearGradient id="g_nova_acc" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#EAB308" />
      <stop offset="100%" stop-color="#FFF1F2" />
    </linearGradient>
    <pattern id="g_nova_grid" width="10" height="10" patternUnits="userSpaceOnUse">
      <path d="M 10 0 L 0 0 0 10" fill="none" stroke="#EAB308" stroke-width="0.35" stroke-opacity="0.25" />
    </pattern>
  </defs>

  <!-- Background Base & Cyber Grid -->
  <circle cx="80" cy="80" r="74" fill="url(#g_nova_bg)" />
  <circle cx="80" cy="80" r="74" fill="url(#g_nova_grid)" />

  <!-- Outer Holographic Rings -->
  <circle cx="80" cy="80" r="72" stroke="#EAB308" stroke-width="1.2" stroke-opacity="0.45" stroke-dasharray="8 4" />
  <circle cx="80" cy="80" r="67" stroke="#EAB308" stroke-width="0.8" stroke-opacity="0.25" />
  <circle cx="80" cy="80" r="76" stroke="#EAB308" stroke-width="1.5" stroke-opacity="0.3" stroke-dasharray="24 12" />

  <!-- Corner Telemetry Brackets -->
  <path d="M 22 42 L 22 22 L 42 22" stroke="#EAB308" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 42 L 138 22 L 118 22" stroke="#EAB308" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 22 118 L 22 138 L 42 138" stroke="#EAB308" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 118 L 138 138 L 118 138" stroke="#EAB308" stroke-width="1.5" stroke-opacity="0.7" fill="none" />

  <!-- Character Back Hair -->
  <path d="M 40 56 C 36 96 46 124 58 130 L 102 130 C 114 124 124 96 120 56 C 120 30 102 22 80 22 C 58 22 40 30 40 56 Z" fill="#854d0e" />

  <!-- Neck & Base Collar -->
  <path d="M 72 96 L 88 96 L 93 118 L 67 118 Z" fill="#ffd8c2" />
  <path d="M 72 98 L 88 98 L 86 108 L 74 108 Z" fill="#f0be9f" />

  <!-- Shoulders & Uniform -->
  
          <!-- High-Voltage Insulated Suit with Arc Reactor Core -->
          <path d="M 38 148 L 48 114 L 68 116 L 80 148 L 92 116 L 112 114 L 122 148 Z" fill="#1c1917" />
          <path d="M 68 116 L 80 148 L 92 116 L 88 96 L 72 96 Z" fill="#292524" />
          <!-- Gold & Cyan Voltage Piping -->
          <line x1="42" y1="128" x2="68" y2="122" stroke="#eab308" stroke-width="1.8" />
          <line x1="118" y1="128" x2="92" y2="122" stroke="#eab308" stroke-width="1.8" />
          <!-- Glowing Arc Reactor Pendant -->
          <circle cx="80" cy="132" r="5" fill="#facc15" stroke="#fef08a" stroke-width="1.2" />
        

  <!-- Face / Jaw Silhouette -->
  <path d="M 52 64 C 52 86 62 102 80 108 C 98 102 108 86 108 64 C 108 48 98 42 80 42 C 62 42 52 48 52 64 Z" fill="#ffe9dc" />
  
  <!-- Subtle Anime Blush -->
  <ellipse cx="63" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />
  <ellipse cx="97" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />

  <!-- Nose & Mouth -->
  <path d="M 79 84 L 81 87" stroke="#d49a7a" stroke-width="1.2" stroke-linecap="round" />
  <path d="M 76 95 Q 80 97 84 95" stroke="#ba6858" stroke-width="1.4" stroke-linecap="round" fill="none" />

  <!-- Left Eye -->
  <g>
    <path d="M 58 64 Q 67 61 74 65" stroke="#a16207" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 59 70 Q 67 66 74 71" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="67" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="67" cy="74.5" rx="4.5" ry="5" fill="url(#g_nova_eye)" />
    <circle cx="67" cy="75" r="2.2" fill="#080c16" />
    <circle cx="65" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="68.5" cy="76" r="0.8" fill="#EAB308" />
    <path d="M 62 78 Q 67 80 72 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Right Eye -->
  <g>
    <path d="M 86 65 Q 93 61 102 64" stroke="#a16207" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 86 71 Q 93 66 101 70" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="93" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="93" cy="74.5" rx="4.5" ry="5" fill="url(#g_nova_eye)" />
    <circle cx="93" cy="75" r="2.2" fill="#080c16" />
    <circle cx="91" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="94.5" cy="76" r="0.8" fill="#EAB308" />
    <path d="M 88 78 Q 93 80 98 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Front Hair & Bangs -->
  
              <!-- Radiant Gold Hair with Twin Barrette Highlights -->
              <path d="M 44 54 Q 60 38 80 38 Q 100 38 116 54 Q 106 68 102 80 Q 96 54 84 52 Q 74 54 62 68 Q 54 68 44 54 Z" fill="url(#g_nova_hair)" />
              <polygon points="44,60 52,60 48,68" fill="#facc15" />
              <polygon points="116,60 108,60 112,68" fill="#facc15" />
            

  <!-- Cybernetic Optical Gear / Specialized Device -->
  
          <!-- Voltage HUD Headset Node -->
          <circle cx="48" cy="74" r="3.5" fill="#eab308" stroke="#fde047" stroke-width="1" />
          <path d="M 48 74 L 56 70" stroke="#facc15" stroke-width="1.2" />
          <path d="M 56 68 L 62 68" stroke="#06b6d4" stroke-width="1.2" />
        

  <!-- Holographic Ambient Ring Overlay -->
  <circle cx="80" cy="80" r="74" stroke="url(#g_nova_acc)" stroke-width="1.5" stroke-opacity="0.5" fill="none" />
  
  <!-- Status Scanline Ray -->
  <line x1="20" y1="130" x2="140" y2="130" stroke="#EAB308" stroke-width="0.6" stroke-opacity="0.3" stroke-dasharray="4 2" />
</svg>`
  },
  {
    id: "mira",
    name: "Diya",
    title: "Business Analyst",
    sector: "Retail & E-commerce",
    image: "/assets/assistants/mira.jpg",
    environment: "E-Commerce Intelligence & Consumer Behavior Studio",
    theme: "#EC4899",
    secondaryTheme: "#f43f5e",
    badgeBg: "rgba(236, 72, 153, 0.15)",
    quote: "Customer intent leaves clear statistical footprints across engagement friction and order timing.",
    bio: "Consumer behavioral scientist modeling customer churn classification, return rate probabilities, and cohort lifetime value.",
    specialties: ["Customer Churn Scoring", "Return Rate Hazard", "Cohort LTV Forecasting"],
    avatarSvg: `<svg class="xr-assistant-avatar" viewBox="0 0 160 160" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="g_mira_bg" cx="50%" cy="45%" r="65%">
      <stop offset="0%" stop-color="#EC4899" stop-opacity="0.32" />
      <stop offset="65%" stop-color="#180F14" stop-opacity="0.88" />
      <stop offset="100%" stop-color="#100A0D" stop-opacity="0.98" />
    </radialGradient>
    <linearGradient id="g_mira_hair" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#f472b6" />
      <stop offset="100%" stop-color="#271720" />
    </linearGradient>
    <linearGradient id="g_mira_eye" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#ec4899" />
      <stop offset="100%" stop-color="#100A0D" />
    </linearGradient>
    <linearGradient id="g_mira_acc" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#EC4899" />
      <stop offset="100%" stop-color="#FFF1F2" />
    </linearGradient>
    <pattern id="g_mira_grid" width="10" height="10" patternUnits="userSpaceOnUse">
      <path d="M 10 0 L 0 0 0 10" fill="none" stroke="#EC4899" stroke-width="0.35" stroke-opacity="0.25" />
    </pattern>
  </defs>

  <!-- Background Base & Cyber Grid -->
  <circle cx="80" cy="80" r="74" fill="url(#g_mira_bg)" />
  <circle cx="80" cy="80" r="74" fill="url(#g_mira_grid)" />

  <!-- Outer Holographic Rings -->
  <circle cx="80" cy="80" r="72" stroke="#EC4899" stroke-width="1.2" stroke-opacity="0.45" stroke-dasharray="8 4" />
  <circle cx="80" cy="80" r="67" stroke="#EC4899" stroke-width="0.8" stroke-opacity="0.25" />
  <circle cx="80" cy="80" r="76" stroke="#EC4899" stroke-width="1.5" stroke-opacity="0.3" stroke-dasharray="24 12" />

  <!-- Corner Telemetry Brackets -->
  <path d="M 22 42 L 22 22 L 42 22" stroke="#EC4899" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 42 L 138 22 L 118 22" stroke="#EC4899" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 22 118 L 22 138 L 42 138" stroke="#EC4899" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 118 L 138 138 L 118 138" stroke="#EC4899" stroke-width="1.5" stroke-opacity="0.7" fill="none" />

  <!-- Character Back Hair -->
  <path d="M 42 56 C 38 94 48 118 60 124 L 100 124 C 112 118 122 94 118 56 C 118 32 102 24 80 24 C 58 24 42 32 42 56 Z" fill="#1f131a" />

  <!-- Neck & Base Collar -->
  <path d="M 72 96 L 88 96 L 93 118 L 67 118 Z" fill="#ffd8c2" />
  <path d="M 72 98 L 88 98 L 86 108 L 74 108 Z" fill="#f0be9f" />

  <!-- Shoulders & Uniform -->
  
          <!-- Luxury Tech Corporate Blazer with Rose Lapels -->
          <path d="M 38 148 L 48 114 L 68 116 L 80 148 L 92 116 L 112 114 L 122 148 Z" fill="#18181b" />
          <path d="M 68 116 L 80 148 L 92 116 L 88 96 L 72 96 Z" fill="#27272a" />
          <polygon points="72,96 80,118 74,120 68,102" fill="#f43f5e" />
          <polygon points="88,96 80,118 86,120 92,102" fill="#f43f5e" />
          <path d="M 48 114 L 68 116 L 76 148 L 38 148 Z" stroke="#ec4899" stroke-width="1.2" stroke-opacity="0.6" fill="#271420" />
          <path d="M 112 114 L 92 116 L 84 148 L 122 148 Z" stroke="#ec4899" stroke-width="1.2" stroke-opacity="0.6" fill="#271420" />
        

  <!-- Face / Jaw Silhouette -->
  <path d="M 52 64 C 52 86 62 102 80 108 C 98 102 108 86 108 64 C 108 48 98 42 80 42 C 62 42 52 48 52 64 Z" fill="#ffe9dc" />
  
  <!-- Subtle Anime Blush -->
  <ellipse cx="63" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />
  <ellipse cx="97" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />

  <!-- Nose & Mouth -->
  <path d="M 79 84 L 81 87" stroke="#d49a7a" stroke-width="1.2" stroke-linecap="round" />
  <path d="M 76 95 Q 80 97 84 95" stroke="#ba6858" stroke-width="1.4" stroke-linecap="round" fill="none" />

  <!-- Left Eye -->
  <g>
    <path d="M 58 64 Q 67 61 74 65" stroke="#271720" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 59 70 Q 67 66 74 71" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="67" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="67" cy="74.5" rx="4.5" ry="5" fill="url(#g_mira_eye)" />
    <circle cx="67" cy="75" r="2.2" fill="#080c16" />
    <circle cx="65" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="68.5" cy="76" r="0.8" fill="#EC4899" />
    <path d="M 62 78 Q 67 80 72 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Right Eye -->
  <g>
    <path d="M 86 65 Q 93 61 102 64" stroke="#271720" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 86 71 Q 93 66 101 70" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="93" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="93" cy="74.5" rx="4.5" ry="5" fill="url(#g_mira_eye)" />
    <circle cx="93" cy="75" r="2.2" fill="#080c16" />
    <circle cx="91" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="94.5" cy="76" r="0.8" fill="#EC4899" />
    <path d="M 88 78 Q 93 80 98 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Front Hair & Bangs -->
  
              <!-- Chic Asymmetric Bob with Magenta Highlight -->
              <path d="M 44 54 Q 60 38 80 38 Q 100 38 116 54 Q 108 68 100 82 Q 94 54 82 52 Q 72 54 58 72 Q 52 68 44 54 Z" fill="#3f2334" />
              <path d="M 46 64 L 50 96 Q 52 82 58 72 Z" fill="url(#g_mira_hair)" />
              <path d="M 80 40 Q 94 40 106 50 Q 98 62 90 60 Z" fill="#ec4899" fill-opacity="0.6" />
            

  <!-- Cybernetic Optical Gear / Specialized Device -->
  
          <!-- Holographic Customer Journey Radar Ring -->
          <circle cx="106" cy="74" r="7" stroke="#ec4899" stroke-width="1.2" stroke-dasharray="3 1" fill="#ec4899" fill-opacity="0.15" />
          <circle cx="106" cy="74" r="2" fill="#f472b6" />
          <path d="M 100 74 L 94 74" stroke="#ec4899" stroke-width="1" />
        

  <!-- Holographic Ambient Ring Overlay -->
  <circle cx="80" cy="80" r="74" stroke="url(#g_mira_acc)" stroke-width="1.5" stroke-opacity="0.5" fill="none" />
  
  <!-- Status Scanline Ray -->
  <line x1="20" y1="130" x2="140" y2="130" stroke="#EC4899" stroke-width="0.6" stroke-opacity="0.3" stroke-dasharray="4 2" />
</svg>`
  },
  {
    id: "elias",
    name: "Rohan",
    title: "Public Policy Analyst",
    sector: "Government & Public Services",
    image: "/assets/assistants/elias.jpg",
    environment: "Civic Governance & Municipal Policy Chamber",
    theme: "#60A5FA",
    secondaryTheme: "#3b82f6",
    badgeBg: "rgba(96, 165, 250, 0.15)",
    quote: "Public trust demands verifiable fairness, transparent equity, and interpretable policy modeling.",
    bio: "Civic data strategist forecasting public program demand, infrastructure investment risk, and municipal service accessibility.",
    specialties: ["Civic Demand Forecasting", "Algorithmic Fairness", "Policy Impact Attribution"],
    avatarSvg: `<svg class="xr-assistant-avatar" viewBox="0 0 160 160" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="g_elias_bg" cx="50%" cy="45%" r="65%">
      <stop offset="0%" stop-color="#60A5FA" stop-opacity="0.32" />
      <stop offset="65%" stop-color="#180F14" stop-opacity="0.88" />
      <stop offset="100%" stop-color="#100A0D" stop-opacity="0.98" />
    </radialGradient>
    <linearGradient id="g_elias_hair" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#94a3b8" />
      <stop offset="100%" stop-color="#1e293b" />
    </linearGradient>
    <linearGradient id="g_elias_eye" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#60a5fa" />
      <stop offset="100%" stop-color="#100A0D" />
    </linearGradient>
    <linearGradient id="g_elias_acc" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#60A5FA" />
      <stop offset="100%" stop-color="#FFF1F2" />
    </linearGradient>
    <pattern id="g_elias_grid" width="10" height="10" patternUnits="userSpaceOnUse">
      <path d="M 10 0 L 0 0 0 10" fill="none" stroke="#60A5FA" stroke-width="0.35" stroke-opacity="0.25" />
    </pattern>
  </defs>

  <!-- Background Base & Cyber Grid -->
  <circle cx="80" cy="80" r="74" fill="url(#g_elias_bg)" />
  <circle cx="80" cy="80" r="74" fill="url(#g_elias_grid)" />

  <!-- Outer Holographic Rings -->
  <circle cx="80" cy="80" r="72" stroke="#60A5FA" stroke-width="1.2" stroke-opacity="0.45" stroke-dasharray="8 4" />
  <circle cx="80" cy="80" r="67" stroke="#60A5FA" stroke-width="0.8" stroke-opacity="0.25" />
  <circle cx="80" cy="80" r="76" stroke="#60A5FA" stroke-width="1.5" stroke-opacity="0.3" stroke-dasharray="24 12" />

  <!-- Corner Telemetry Brackets -->
  <path d="M 22 42 L 22 22 L 42 22" stroke="#60A5FA" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 42 L 138 22 L 118 22" stroke="#60A5FA" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 22 118 L 22 138 L 42 138" stroke="#60A5FA" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 118 L 138 138 L 118 138" stroke="#60A5FA" stroke-width="1.5" stroke-opacity="0.7" fill="none" />

  <!-- Character Back Hair -->
  <path d="M 46 56 C 44 88 52 112 64 116 L 96 116 C 108 112 116 88 114 56 C 114 32 100 24 80 24 C 60 24 46 32 46 56 Z" fill="#0f172a" />

  <!-- Neck & Base Collar -->
  <path d="M 72 96 L 88 96 L 93 118 L 67 118 Z" fill="#ffd8c2" />
  <path d="M 72 98 L 88 98 L 86 108 L 74 108 Z" fill="#f0be9f" />

  <!-- Shoulders & Uniform -->
  
          <!-- Diplomatic High-Collar Civic Coat with Silver Filigree -->
          <path d="M 38 148 L 48 114 L 68 116 L 80 148 L 92 116 L 112 114 L 122 148 Z" fill="#1e293b" />
          <path d="M 68 116 L 80 148 L 92 116 L 88 96 L 72 96 Z" fill="#0f172a" />
          <line x1="68" y1="102" x2="92" y2="102" stroke="#60a5fa" stroke-width="1.8" />
          <!-- Civic Emblem Crest Pin -->
          <circle cx="58" cy="128" r="3.5" fill="#93c5fd" />
          <polygon points="58,125 61,130 55,130" fill="#1e293b" />
        

  <!-- Face / Jaw Silhouette -->
  <path d="M 52 64 C 52 86 62 102 80 108 C 98 102 108 86 108 64 C 108 48 98 42 80 42 C 62 42 52 48 52 64 Z" fill="#ffe9dc" />
  
  <!-- Subtle Anime Blush -->
  <ellipse cx="63" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />
  <ellipse cx="97" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />

  <!-- Nose & Mouth -->
  <path d="M 79 84 L 81 87" stroke="#d49a7a" stroke-width="1.2" stroke-linecap="round" />
  <path d="M 76 95 Q 80 97 84 95" stroke="#ba6858" stroke-width="1.4" stroke-linecap="round" fill="none" />

  <!-- Left Eye -->
  <g>
    <path d="M 58 64 Q 67 61 74 65" stroke="#1e293b" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 59 70 Q 67 66 74 71" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="67" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="67" cy="74.5" rx="4.5" ry="5" fill="url(#g_elias_eye)" />
    <circle cx="67" cy="75" r="2.2" fill="#080c16" />
    <circle cx="65" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="68.5" cy="76" r="0.8" fill="#60A5FA" />
    <path d="M 62 78 Q 67 80 72 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Right Eye -->
  <g>
    <path d="M 86 65 Q 93 61 102 64" stroke="#1e293b" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 86 71 Q 93 66 101 70" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="93" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="93" cy="74.5" rx="4.5" ry="5" fill="url(#g_elias_eye)" />
    <circle cx="93" cy="75" r="2.2" fill="#080c16" />
    <circle cx="91" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="94.5" cy="76" r="0.8" fill="#60A5FA" />
    <path d="M 88 78 Q 93 80 98 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Front Hair & Bangs -->
  
              <!-- Distinguished Silver-Temple Haircut -->
              <path d="M 48 54 Q 64 36 80 36 Q 96 36 112 54 Q 104 44 94 42 Q 80 42 66 44 Q 56 46 48 54 Z" fill="#1e293b" />
              <!-- Silver Temples -->
              <path d="M 48 56 L 54 74 L 58 60 Z" fill="url(#g_elias_hair)" />
              <path d="M 112 56 L 106 74 L 102 60 Z" fill="url(#g_elias_hair)" />
            

  <!-- Cybernetic Optical Gear / Specialized Device -->
  
          <!-- Blue Civic Communicator Earpiece with State Seal Reticle -->
          <circle cx="112" cy="74" r="3.5" fill="#3b82f6" stroke="#93c5fd" stroke-width="1" />
          <path d="M 108 74 L 100 74" stroke="#60a5fa" stroke-width="1.2" />
        

  <!-- Holographic Ambient Ring Overlay -->
  <circle cx="80" cy="80" r="74" stroke="url(#g_elias_acc)" stroke-width="1.5" stroke-opacity="0.5" fill="none" />
  
  <!-- Status Scanline Ray -->
  <line x1="20" y1="130" x2="140" y2="130" stroke="#60A5FA" stroke-width="0.6" stroke-opacity="0.3" stroke-dasharray="4 2" />
</svg>`
  },
  {
    id: "xira",
    name: "Aadhya",
    title: "AI Data Scientist",
    sector: "Other / Custom",
    image: "/assets/assistants/xira.jpg",
    environment: "Enterprise Cross-Domain AI Innovation Laboratory",
    theme: "#C084FC",
    secondaryTheme: "#E11D48",
    badgeBg: "rgba(192, 132, 252, 0.15)",
    quote: "No black boxes permitted. If an AI cannot explain its reasoning, it is not ready for high-stakes decisions.",
    bio: "Lead architect of the XRisk Explainable AI core, specializing in standardized feature coefficient attribution, transparent methodology, and tabular risk prediction.",
    specialties: ["Standardized Feature Weights", "Multi-Domain Tabular ML", "Decision Boundary Auditing"],
    avatarSvg: `<svg class="xr-assistant-avatar" viewBox="0 0 160 160" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="g_xira_bg" cx="50%" cy="45%" r="65%">
      <stop offset="0%" stop-color="#C084FC" stop-opacity="0.32" />
      <stop offset="65%" stop-color="#180F14" stop-opacity="0.88" />
      <stop offset="100%" stop-color="#100A0D" stop-opacity="0.98" />
    </radialGradient>
    <linearGradient id="g_xira_hair" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#E11D48" />
      <stop offset="100%" stop-color="#6b21a8" />
    </linearGradient>
    <linearGradient id="g_xira_eye" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#a855f7" />
      <stop offset="100%" stop-color="#100A0D" />
    </linearGradient>
    <linearGradient id="g_xira_acc" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#C084FC" />
      <stop offset="100%" stop-color="#FFF1F2" />
    </linearGradient>
    <pattern id="g_xira_grid" width="10" height="10" patternUnits="userSpaceOnUse">
      <path d="M 10 0 L 0 0 0 10" fill="none" stroke="#C084FC" stroke-width="0.35" stroke-opacity="0.25" />
    </pattern>
  </defs>

  <!-- Background Base & Cyber Grid -->
  <circle cx="80" cy="80" r="74" fill="url(#g_xira_bg)" />
  <circle cx="80" cy="80" r="74" fill="url(#g_xira_grid)" />

  <!-- Outer Holographic Rings -->
  <circle cx="80" cy="80" r="72" stroke="#C084FC" stroke-width="1.2" stroke-opacity="0.45" stroke-dasharray="8 4" />
  <circle cx="80" cy="80" r="67" stroke="#C084FC" stroke-width="0.8" stroke-opacity="0.25" />
  <circle cx="80" cy="80" r="76" stroke="#C084FC" stroke-width="1.5" stroke-opacity="0.3" stroke-dasharray="24 12" />

  <!-- Corner Telemetry Brackets -->
  <path d="M 22 42 L 22 22 L 42 22" stroke="#C084FC" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 42 L 138 22 L 118 22" stroke="#C084FC" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 22 118 L 22 138 L 42 138" stroke="#C084FC" stroke-width="1.5" stroke-opacity="0.7" fill="none" />
  <path d="M 138 118 L 138 138 L 118 138" stroke="#C084FC" stroke-width="1.5" stroke-opacity="0.7" fill="none" />

  <!-- Character Back Hair -->
  <path d="M 36 54 C 32 98 44 128 58 134 L 102 134 C 116 128 128 98 124 54 C 124 28 102 20 80 20 C 58 20 36 28 36 54 Z" fill="#3b0764" />

  <!-- Neck & Base Collar -->
  <path d="M 72 96 L 88 96 L 93 118 L 67 118 Z" fill="#ffd8c2" />
  <path d="M 72 98 L 88 98 L 86 108 L 74 108 Z" fill="#f0be9f" />

  <!-- Shoulders & Uniform -->
  
          <!-- Flagship Quantum Research Coat with Holographic Neural Nodes -->
          <path d="M 38 148 L 48 114 L 68 116 L 80 148 L 92 116 L 112 114 L 122 148 Z" fill="#0d1536" />
          <path d="M 68 116 L 80 148 L 92 116 L 88 96 L 72 96 Z" fill="#182660" />
          <!-- Violet & Cyan Dual Lapels -->
          <polygon points="72,96 80,120 74,122 68,102" fill="#a855f7" />
          <polygon points="88,96 80,120 86,122 92,102" fill="#FB7185" />
          <!-- Neural Decision Tree Floating Node -->
          <circle cx="80" cy="132" r="4.5" fill="#a855f7" stroke="#FB7185" stroke-width="1.2" />
        

  <!-- Face / Jaw Silhouette -->
  <path d="M 52 64 C 52 86 62 102 80 108 C 98 102 108 86 108 64 C 108 48 98 42 80 42 C 62 42 52 48 52 64 Z" fill="#ffe9dc" />
  
  <!-- Subtle Anime Blush -->
  <ellipse cx="63" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />
  <ellipse cx="97" cy="82" rx="6" ry="2.5" fill="#f43f5e" fill-opacity="0.18" />

  <!-- Nose & Mouth -->
  <path d="M 79 84 L 81 87" stroke="#d49a7a" stroke-width="1.2" stroke-linecap="round" />
  <path d="M 76 95 Q 80 97 84 95" stroke="#ba6858" stroke-width="1.4" stroke-linecap="round" fill="none" />

  <!-- Left Eye -->
  <g>
    <path d="M 58 64 Q 67 61 74 65" stroke="#6b21a8" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 59 70 Q 67 66 74 71" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="67" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="67" cy="74.5" rx="4.5" ry="5" fill="url(#g_xira_eye)" />
    <circle cx="67" cy="75" r="2.2" fill="#080c16" />
    <circle cx="65" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="68.5" cy="76" r="0.8" fill="#C084FC" />
    <path d="M 62 78 Q 67 80 72 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Right Eye -->
  <g>
    <path d="M 86 65 Q 93 61 102 64" stroke="#6b21a8" stroke-width="1.6" stroke-linecap="round" fill="none" />
    <path d="M 86 71 Q 93 66 101 70" stroke="#111827" stroke-width="2.2" stroke-linecap="round" fill="none" />
    <ellipse cx="93" cy="74" rx="6" ry="5.5" fill="#ffffff" />
    <ellipse cx="93" cy="74.5" rx="4.5" ry="5" fill="url(#g_xira_eye)" />
    <circle cx="93" cy="75" r="2.2" fill="#080c16" />
    <circle cx="91" cy="72" r="1.5" fill="#ffffff" />
    <circle cx="94.5" cy="76" r="0.8" fill="#C084FC" />
    <path d="M 88 78 Q 93 80 98 78" stroke="#374151" stroke-width="0.8" fill="none" />
  </g>

  <!-- Front Hair & Bangs -->
  
              <!-- Dynamic Violet & Electric Cyan Dual-Tone Hair -->
              <path d="M 42 52 Q 60 34 80 34 Q 100 34 118 52 Q 108 68 102 82 Q 96 52 82 50 Q 72 52 60 70 Q 52 68 42 52 Z" fill="#7e22ce" />
              <!-- Cyan Holographic Hair Highlights -->
              <path d="M 44 60 Q 40 82 48 98 Q 52 82 56 70 Z" fill="#FB7185" fill-opacity="0.7" />
              <path d="M 116 60 Q 120 82 112 98 Q 108 82 104 70 Z" fill="#a855f7" />
              <path d="M 70 36 Q 80 26 90 36 Q 82 52 80 58 Q 78 52 70 36 Z" fill="#c084fc" />
            

  <!-- Cybernetic Optical Gear / Specialized Device -->
  
          <!-- Holographic Floating AI Neural Crown & Quantum Visor -->
          <circle cx="80" cy="32" r="16" stroke="#FB7185" stroke-width="1" stroke-dasharray="4 2" fill="none" />
          <circle cx="80" cy="16" r="2.2" fill="#FB7185" />
          <circle cx="68" cy="22" r="1.8" fill="#a855f7" />
          <circle cx="92" cy="22" r="1.8" fill="#a855f7" />
          <!-- Dual Quantum Sensor Implants Beside Eyes -->
          <circle cx="50" cy="74" r="2.5" fill="#FB7185" stroke="#ffffff" stroke-width="0.8" />
          <circle cx="110" cy="74" r="2.5" fill="#a855f7" stroke="#ffffff" stroke-width="0.8" />
        

  <!-- Holographic Ambient Ring Overlay -->
  <circle cx="80" cy="80" r="74" stroke="url(#g_xira_acc)" stroke-width="1.5" stroke-opacity="0.5" fill="none" />
  
  <!-- Status Scanline Ray -->
  <line x1="20" y1="130" x2="140" y2="130" stroke="#C084FC" stroke-width="0.6" stroke-opacity="0.3" stroke-dasharray="4 2" />
</svg>`
  }
];

export const SECTOR_ACCENTS = {
  "Healthcare": "#22D3EE",
  "Finance & Banking": "#F59E0B",
  "Education": "#A78BFA",
  "Cybersecurity": "#F43F5E",
  "Environment & Climate": "#10B981",
  "Manufacturing & Industry": "#F97316",
  "Agriculture": "#84CC16",
  "Transportation & Logistics": "#38BDF8",
  "Energy": "#EAB308",
  "Retail & E-commerce": "#EC4899",
  "Government & Public Services": "#60A5FA",
  "Other / Custom": "#C084FC",
};

export function hexToRgb(hex) {
  const clean = hex.replace("#", "");
  const num = parseInt(clean, 16);
  return `${(num >> 16) & 255}, ${(num >> 8) & 255}, ${num & 255}`;
}


export function getActiveSector(s) {
  if (
    (s.activeView === "explainability" || s.activeView === "insights") &&
    s.result?.dataset_source?.sector
  ) {
    return s.result.dataset_source.sector;
  }
  if (s.sourceMode === "library" && s.selectedLibraryDataset) {
    return s.selectedLibraryDataset.sector;
  }
  return s.selectedSectorForUpload || "Healthcare";
}

export function getActiveAssistant(s) {
  if (s.userAssistantOverride) {
    const found = AI_ASSISTANTS.find((a) => a.id === s.userAssistantOverride);
    if (found) return found;
  }
  const sec = getActiveSector(s);
  const found = AI_ASSISTANTS.find((a) => a.sector === sec);
  return found || AI_ASSISTANTS[AI_ASSISTANTS.length - 1];
}

export function getAssistantState(s) {
  if (s.isSubmitting) {
    return "processing";
  }
  if (s.activeView === "explainability") {
    return "explanation";
  }
  if (s.result && s.result.primary_prediction) {
    const code = String(s.result.primary_prediction.risk_assessment?.code || "").toUpperCase();
    if (code === "HIGH_RISK" || code === "MODERATE_RISK") {
      return "high_risk_alert";
    }
    if (code === "LOW_RISK" || code === "NO_RISK") {
      return "success";
    }
  }
  if (s.wizardStep === 2 || (s.csvMeta && s.wizardStep === 1)) {
    return "analyzing";
  }
  if (s.activeView === "workspace" && s.wizardStep === 1 && !s.result) {
    return "greeting";
  }
  return "idle";
}

export function getAssistantStatusInfo(aState) {
  switch (aState) {
    case "processing":
      return { label: "INFERENCE PIPELINE RUNNING", color: "#3b82f6", icon: "⚡" };
    case "high_risk_alert":
      return { label: "HIGH RISK DETECTED", color: "#f43f5e", icon: "⚠" };
    case "success":
      return { label: "RISK PROFILE NOMINAL", color: "#10b981", icon: "✔" };
    case "explanation":
      return { label: "XAI DEBRIEF READY", color: "#a855f7", icon: "🔍" };
    case "analyzing":
      return { label: "ANALYZING METRICS", color: "#f59e0b", icon: "⚙" };
    case "greeting":
      return { label: "ACTIVE SPECIALIST", color: "#E11D48", icon: "◈" };
    default:
      return { label: "SYSTEM STANDBY", color: "#FB7185", icon: "●" };
  }
}

export function getAssistantDialogue(assistant, aState, s) {
  const activeSector = getActiveSector(s);
  const datasetName =
    s.selectedLibraryDataset?.name ||
    s.csvMeta?.filename ||
    s.file?.name ||
    "verified sector benchmark";
  const rowCount = s.csvMeta?.rowCount || s.selectedLibraryDataset?.row_count || 0;
  const colCount = s.csvMeta?.headers?.length || (s.columnSchema?.length) || 0;
  const targetCol = s.targetColumn || "Risk Target";
  const taskType = s.taskType || "auto";

  if (aState === "processing") {
    const selOpt =
      getModelsForTask(resolveEffectiveTaskType()).find(
        (m) => m.id === s.selectedModelType
      ) || null;
    const isTreeSel = selOpt?.family === "tree";
    const selLabel = selOpt ? selOpt.label : "selected ML estimator";
    return `Executing machine learning pipeline: preprocessing feature matrix, establishing train/test splits, fitting ${selLabel}, and computing ${isTreeSel ? "tree impurity + SHAP TreeExplainer + LIME" : "standardized coefficients + SHAP LinearExplainer + LIME"} attributions...`;
  }

  if (aState === "high_risk_alert") {
    const primary = s.result?.primary_prediction;
    const cat = primary?.risk_assessment?.category || "Elevated Risk";
    const isCls = s.result?.task_type === "classification";
    let metricText = "";
    if (isCls) {
      const { riskProbPct, certaintyPct } = resolveClassificationRiskAndCertainty(s.result, primary);
      if (riskProbPct !== null && certaintyPct !== null) {
        metricText = `risk probability ${riskProbPct.toFixed(1)}% (certainty ${certaintyPct.toFixed(1)}%)`;
      } else if (certaintyPct !== null) {
        metricText = `prediction certainty ${certaintyPct.toFixed(1)}%`;
      } else {
        metricText = `class ${primary?.predicted_class ?? "N/A"}`;
      }
    } else {
      const valStr = formatExactNumericalPrediction(primary?.predicted_value);
      const unitStr = primary?.risk_assessment?.units ? ` ${primary.risk_assessment.units}` : "";
      metricText = `predicted output ${valStr}${unitStr}`;
    }
    const topFeats = (primary?.top_factors || primary?.shap_summary || [])
      .slice(0, 2)
      .map((f) => `${f.feature} (${f.direction || (f.linear_contribution > 0 ? "+" : "-")})`)
      .join(", ");
    return `Elevated Risk Alert: Instance evaluated with ${metricText} (${cat}). ${
      topFeats ? `Primary risk drivers: ${topFeats}. ` : ""
    }Immediate domain review recommended. Inspect Explainability below for complete decision breakdown.`;
  }

  if (aState === "success") {
    const primary = s.result?.primary_prediction;
    const cat = primary?.risk_assessment?.category || "Nominal / Low Risk";
    const isCls = s.result?.task_type === "classification";
    let metricText = "";
    if (isCls) {
      const { riskProbPct, certaintyPct } = resolveClassificationRiskAndCertainty(s.result, primary);
      if (riskProbPct !== null && certaintyPct !== null) {
        metricText = `risk probability ${riskProbPct.toFixed(1)}% (certainty ${certaintyPct.toFixed(1)}%)`;
      } else if (certaintyPct !== null) {
        metricText = `prediction certainty ${certaintyPct.toFixed(1)}%`;
      } else {
        metricText = `class ${primary?.predicted_class ?? "N/A"}`;
      }
    } else {
      const valStr = formatExactNumericalPrediction(primary?.predicted_value);
      const unitStr = primary?.risk_assessment?.units ? ` ${primary.risk_assessment.units}` : "";
      metricText = `predicted output ${valStr}${unitStr}`;
    }
    return `Risk Profile Nominal: Evaluated instance indicates stable operating boundaries with ${metricText} (${cat}). All domain parameters remain comfortably within baseline tolerances.`;
  }

  if (aState === "explanation") {
    const modelName = formatModelDisplayName(
      s.result?.model?.name || s.result?.model?.selected_model || "L2_Logistic_Regression"
    );
    const isTreeExp = isTreeExplainabilityPayload(s.result?.explanation, s.result);
    return isTreeExp
      ? `Deconstructing model reasoning for ${modelName}. Global split impurity measures influence magnitude while SHAP TreeExplainer and LIME compute exact local directional attributions.`
      : `Deconstructing model reasoning for ${modelName}. Feature contributions illustrate standardized model coefficient weights paired with analytical SHAP LinearExplainer and LIME local attributions.`;
  }

  if (aState === "analyzing") {
    if (s.wizardStep === 2) {
      const featCount = Math.max(0, colCount - 1);
      return `Auditing ${featCount} feature dimensions for ${assistant.sector}. Inputs are initialized with empirical medians. Modify any feature to run inference.`;
    }
    return `Auditing dataset '${datasetName}' (${rowCount} records, ${colCount} columns). Target variable set to '${targetCol}' (${taskType}). Proceed to Step 2 to configure feature inputs.`;
  }

  if (aState === "greeting") {
    return `Greetings, I am ${assistant.name}, ${assistant.title}. Specialized for ${assistant.sector} risk prediction. Select a verified benchmark dataset below or upload your domain CSV to begin.`;
  }

  return `${assistant.name} online. Monitoring ${assistant.sector} predictive framework. Select a dataset or initialize an inference run to commence analysis.`;
}

export function renderAssistantHUD(s, isCompact = false) {
  const assistant = getActiveAssistant(s);
  const aState = getAssistantState(s);
  const statusInfo = getAssistantStatusInfo(aState);
  const dialogueText = getAssistantDialogue(assistant, aState, s);
  const activeSector = getActiveSector(s);

  if (s.assistantMinimized) {
    return `
      <section class="xr-assistant-dock xr-assistant-dock-minimized state-${aState}" aria-label="AI Assistant Minimized">
        <div class="xr-assistant-dock-min-inner">
          <div class="xr-assistant-avatar-thumb" style="border-color:${assistant.theme}">
            <img src="${assistant.image || `/assets/assistants/${assistant.id}.jpg`}" alt="${escapeHtml(assistant.name)}" class="xr-assistant-photo-thumb" onerror="this.style.display='none'; if(this.nextElementSibling) this.nextElementSibling.style.display='block';" />
            <div style="display:none;width:100%;height:100%">${assistant.avatarSvg}</div>
          </div>
          <div class="xr-assistant-min-text">
            <strong>${escapeHtml(assistant.name)}</strong> (${escapeHtml(assistant.title)}) &mdash;
            <span class="xr-assistant-min-status" style="color:${statusInfo.color}">${statusInfo.label}</span>:
            <span class="xr-assistant-min-msg">${escapeHtml(dialogueText.slice(0, 105))}...</span>
          </div>
          <div class="xr-assistant-min-actions">
            <button type="button" class="xr-assistant-btn-action-sm" id="xr-open-assistant-modal">Roster</button>
            <button type="button" class="xr-assistant-btn-icon-sm" id="xr-assistant-toggle-dock">Expand ▲</button>
          </div>
        </div>
      </section>
    `;
  }

  return `
    <section class="xr-assistant-dock state-${aState} ${isCompact ? "xr-assistant-dock-compact" : ""}" aria-label="AI Risk Intelligence Assistant">
      <div class="xr-assistant-dock-inner">
        <!-- Holographic Avatar Container -->
        <div class="xr-assistant-avatar-box" style="border-color:${assistant.theme}; box-shadow: 0 0 24px ${assistant.theme}33;">
          <div class="xr-assistant-avatar-svg-wrap">
            <img src="${assistant.image || `/assets/assistants/${assistant.id}.jpg`}" alt="${escapeHtml(assistant.name)}" class="xr-assistant-photo" onerror="this.style.display='none'; if(this.nextElementSibling) this.nextElementSibling.style.display='block';" />
            <div style="display:none;width:100%;height:100%">${assistant.avatarSvg}</div>
          </div>
          <div class="xr-assistant-status-ring" style="border-color:${statusInfo.color}55;"></div>
        </div>

        <!-- Assistant Bio & Live Dialogue Terminal -->
        <div class="xr-assistant-content">
          <div class="xr-assistant-meta-row">
            <div class="xr-assistant-identity">
              <div class="xr-assistant-name-wrap">
                <span class="xr-assistant-name">${escapeHtml(assistant.name)}</span>
                <span class="xr-assistant-title">${escapeHtml(assistant.title)}</span>
              </div>
              <span class="xr-assistant-sector-pill" style="border-color:${assistant.theme}66; background:${assistant.badgeBg}; color:${assistant.theme};">
                ${escapeHtml(assistant.sector)}
              </span>
            </div>

            <div class="xr-assistant-status-pill state-${aState}" style="border-color:${statusInfo.color}66; color:${statusInfo.color}; background:rgba(6, 11, 25, 0.7);">
              <span class="xr-assistant-status-dot" style="background:${statusInfo.color}; box-shadow: 0 0 10px ${statusInfo.color};"></span>
              <span>${statusInfo.icon} ${statusInfo.label}</span>
            </div>
          </div>

          <!-- Dialogue Terminal Bubble -->
          <div class="xr-assistant-speech">
            <div class="xr-assistant-speech-prompt">&gt;_</div>
            <div class="xr-assistant-speech-body">
              <p class="xr-assistant-speech-text">${escapeHtml(dialogueText)}</p>
              <div class="xr-assistant-quote">
                <em>"${escapeHtml(assistant.quote)}"</em>
              </div>
            </div>
          </div>

          <!-- Action Controls -->
          <div class="xr-assistant-actions">
            <button type="button" class="xr-assistant-btn-action" id="xr-open-assistant-modal">
              <svg class="xr-mini-icon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>
              <span>Change Assistant (12 Specialists)</span>
            </button>

            ${
              s.userAssistantOverride
                ? `<button type="button" class="xr-assistant-btn-secondary" id="xr-assistant-auto-sync">
                    <span>Reset to Sector (${escapeHtml(activeSector)})</span>
                   </button>`
                : `<span class="xr-assistant-sync-indicator" title="Auto-synchronizing with active sector">
                    <span>⚡ Auto-Synced with ${escapeHtml(activeSector)}</span>
                   </span>`
            }

            <button type="button" class="xr-assistant-btn-icon" id="xr-assistant-toggle-dock" title="${s.assistantMinimized ? "Expand Assistant" : "Minimize Assistant"}">
              ${s.assistantMinimized ? "▼ Expand" : "▲ Minimize"}
            </button>
          </div>
        </div>
      </div>
    </section>
  `;
}

export function renderAssistantModal(s) {
  if (!s.showAssistantModal) return "";

  const activeAssistant = getActiveAssistant(s);
  const activeSector = getActiveSector(s);

  return `
    <div class="xr-modal-backdrop xr-modal-active" id="xr-assistant-modal-backdrop">
      <div class="xr-modal-card xr-assistant-roster-modal" role="dialog" aria-modal="true" aria-labelledby="xr-roster-title">
        <div class="xr-modal-header">
          <div style="display:flex;align-items:center;gap:0.75rem">
            <div class="xr-modal-header-icon" style="background:rgba(225, 29, 72, 0.15);color:#FB7185;border:1px solid rgba(225, 29, 72, 0.35)">
              <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>
            </div>
            <div>
              <h2 id="xr-roster-title" class="xr-modal-title">Sector AI Assistant Roster</h2>
              <p class="xr-modal-subtitle">12 specialized domain intelligences engineered for explainable risk modeling.</p>
            </div>
          </div>
          <button type="button" class="xr-modal-close" id="xr-close-assistant-modal" aria-label="Close Modal">&times;</button>
        </div>

        <!-- Mode bar: Auto Sync or Custom Lock -->
        <div class="xr-roster-sync-bar">
          <div style="display:flex;align-items:center;gap:0.5rem">
            <span>Selection Mode:</span>
            ${
              s.userAssistantOverride
                ? `<span class="xr-badge-override">Locked to ${escapeHtml(activeAssistant.name)}</span>`
                : `<span class="xr-badge-synced">⚡ Auto-Synchronized with Active Sector (${escapeHtml(activeSector)})</span>`
            }
          </div>
          <div>
            ${
              s.userAssistantOverride
                ? `<button type="button" class="xr-btn-secondary xr-btn-sm" id="xr-modal-auto-sync">Auto-Sync with Active Sector (${escapeHtml(activeSector)})</button>`
                : `<span style="font-size:0.8rem;color:#94a3b8">Select any specialist below to customize your session assistant.</span>`
            }
          </div>
        </div>

        <!-- 12 Character Cards Grid -->
        <div class="xr-assistant-roster-grid">
          ${AI_ASSISTANTS.map((a) => {
            const isCurrentActive = a.id === activeAssistant.id;
            return `
              <div class="xr-assistant-roster-card ${isCurrentActive ? "xr-roster-card-active" : ""}" style="border-color:${isCurrentActive ? a.theme : "rgba(30, 58, 110, 0.45)"}">
                <div class="xr-roster-card-header">
                  <div class="xr-roster-avatar-wrap" style="border-color:${a.theme}">
                    <img src="${a.image || `/assets/assistants/${a.id}.jpg`}" alt="${escapeHtml(a.name)}" class="xr-roster-avatar-img" onerror="this.style.display='none'; if(this.nextElementSibling) this.nextElementSibling.style.display='block';" />
                    <div style="display:none;width:100%;height:100%">${a.avatarSvg}</div>
                  </div>
                  <div class="xr-roster-meta">
                    <div class="xr-roster-name" style="color:${a.theme}">${escapeHtml(a.name)}</div>
                    <div class="xr-roster-title">${escapeHtml(a.title)}</div>
                    <div class="xr-roster-sector-badge" style="border-color:${a.theme}55; color:${a.theme}; background:${a.badgeBg}">
                      ${escapeHtml(a.sector)}
                    </div>
                  </div>
                </div>

                <p class="xr-roster-bio">${escapeHtml(a.bio)}</p>

                <div class="xr-roster-specialties">
                  ${a.specialties.map((spec) => `<span class="xr-roster-spec-chip">${escapeHtml(spec)}</span>`).join("")}
                </div>

                <div class="xr-roster-quote">
                  <em>"${escapeHtml(a.quote)}"</em>
                </div>

                <div class="xr-roster-footer">
                  ${
                    isCurrentActive
                      ? `<button type="button" class="xr-btn-active-assistant" disabled style="background:${a.badgeBg}; border-color:${a.theme}; color:${a.theme}">
                          ✓ Active Assistant
                         </button>`
                      : `<button type="button" class="xr-btn-select-assistant" data-select-assistant="${a.id}">
                          Select ${escapeHtml(a.name)}
                         </button>`
                  }
                </div>
              </div>
            `;
          }).join("")}
        </div>
      </div>
    </div>
  `;
}


function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

/**
 * Render the 4-level semantic risk badge required by Part 4:
 * - NO RISK       -> GREEN  (#15803d)
 * - LOW RISK      -> YELLOW (#a16207)
 * - MODERATE RISK -> ORANGE (#c2410c)
 * - HIGH RISK     -> RED    (#b91c1c)
 * Always includes icon + text label (never color alone).
 */
function renderRiskBadge(riskAssessment, isLarge = false) {
  if (!riskAssessment) return "";
  const code = String(riskAssessment.code || "UNMAPPED").toUpperCase();
  const category = riskAssessment.category || "UNMAPPED";
  const sizeClass = isLarge ? "xr-risk-pill-lg" : "";

  if (code === "NO_RISK") {
    return `<span class="xr-risk-pill xr-risk-no ${sizeClass}" title="${escapeHtml(
      riskAssessment.mapping_basis || "No Risk"
    )}"><span>✓</span> <span>${escapeHtml(category)}</span></span>`;
  }
  if (code === "LOW_RISK") {
    return `<span class="xr-risk-pill xr-risk-low ${sizeClass}" title="${escapeHtml(
      riskAssessment.mapping_basis || "Low Risk"
    )}"><span>◐</span> <span>${escapeHtml(category)}</span></span>`;
  }
  if (code === "MODERATE_RISK") {
    return `<span class="xr-risk-pill xr-risk-moderate ${sizeClass}" title="${escapeHtml(
      riskAssessment.mapping_basis || "Moderate Risk"
    )}"><span>▲</span> <span>${escapeHtml(category)}</span></span>`;
  }
  if (code === "HIGH_RISK") {
    return `<span class="xr-risk-pill xr-risk-high ${sizeClass}" title="${escapeHtml(
      riskAssessment.mapping_basis || "High Risk"
    )}"><span>◆</span> <span>${escapeHtml(category)}</span></span>`;
  }
  return `<span class="xr-risk-pill xr-risk-unmapped ${sizeClass}" title="${escapeHtml(
    riskAssessment.mapping_basis || "Raw model output"
  )}"><span>●</span> <span>${escapeHtml(category)}</span></span>`;
}

function getHeroColorClass(riskAssessment) {
  if (!riskAssessment) return "";
  const code = String(riskAssessment.code || "").toUpperCase();
  if (code === "NO_RISK") return "xr-hero-green";
  if (code === "LOW_RISK") return "xr-hero-yellow";
  if (code === "MODERATE_RISK") return "xr-hero-orange";
  if (code === "HIGH_RISK") return "xr-hero-red";
  return "";
}

const _EXPLICIT_BENIGN_LABELS = new Set([
  "0", "no_risk", "no risk", "none", "normal", "normal_operation",
  "low_risk", "low risk", "low", "minor", "minimal",
  "safe", "healthy", "benign", "on_time", "retained",
  "clear", "negative", "no", "false"
]);

const _EXPLICIT_ADVERSE_LABELS = new Set([
  "1", "high", "high_risk", "high risk", "critical", "severe",
  "elevated", "alert", "intrusion", "failure", "failure_imminent",
  "imminent_failure", "delayed", "churned", "dropout", "readmitted",
  "default", "fraud", "positive", "yes", "true", "adverse"
]);

function isBenignClassLabel(label) {
  const kl = String(label ?? "").trim().toLowerCase();
  if (!kl) return false;
  if (_EXPLICIT_BENIGN_LABELS.has(kl)) return true;
  return (
    kl.startsWith("low_") ||
    kl.startsWith("low ") ||
    kl.startsWith("no_") ||
    kl.startsWith("no ") ||
    kl.includes("safe") ||
    kl.includes("benign")
  );
}

function isAdverseClassLabel(label) {
  const kl = String(label ?? "").trim().toLowerCase();
  if (!kl || isBenignClassLabel(kl)) return false;
  if (_EXPLICIT_ADVERSE_LABELS.has(kl)) return true;
  return (
    kl.includes("high") ||
    kl.includes("adverse") ||
    kl.includes("critical") ||
    kl.includes("severe") ||
    kl.includes("fraud") ||
    kl.includes("default") ||
    kl.includes("intrusion") ||
    kl.includes("failure")
  );
}

/**
 * Independently resolve Classification Risk Probability (adverse-class posterior)
 * and Prediction Certainty (maximum class posterior) from actual backend payloads.
 * Never interchanges adverse-class Risk Probability with maximum-class Certainty.
 */
export function resolveClassificationRiskAndCertainty(resultObj, recordObj) {
  const rec = recordObj || resultObj?.primary_prediction || null;
  const probs = rec?.probabilities && typeof rec.probabilities === "object" ? rec.probabilities : null;
  const risk = rec?.risk_assessment || resultObj?.primary_prediction?.risk_assessment || null;
  const classes = resultObj?.model?.classes || resultObj?.model_info?.classes || [];

  let certaintyPct = null;
  let winningClass = rec?.predicted_class != null ? String(rec.predicted_class) : null;

  if (probs) {
    const entries = Object.entries(probs)
      .map(([k, v]) => [String(k), Number(v)])
      .filter(([, v]) => Number.isFinite(v));
    if (entries.length > 0) {
      entries.sort((a, b) => b[1] - a[1]);
      certaintyPct = Number((entries[0][1] * 100).toFixed(1));
      if (!winningClass) {
        winningClass = entries[0][0];
      }
    }
  }

  let adverseClass = null;
  let riskProbPct = null;

  const backendPosClass = risk?.positive_risk_class || null;
  const metricsPosClass = resultObj?.metrics?.positive_class || resultObj?.model_info?.positive_class || null;

  if (risk?.risk_percentage !== undefined && risk?.risk_percentage !== null && Number.isFinite(Number(risk.risk_percentage))) {
    riskProbPct = Number(Number(risk.risk_percentage).toFixed(1));
    adverseClass = backendPosClass || metricsPosClass || null;
  } else if (backendPosClass && probs && probs[backendPosClass] !== undefined && Number.isFinite(Number(probs[backendPosClass]))) {
    adverseClass = String(backendPosClass);
    riskProbPct = Number((Number(probs[backendPosClass]) * 100).toFixed(1));
  } else if (risk?.risk_score !== undefined && risk?.risk_score !== null && Number.isFinite(Number(risk.risk_score))) {
    riskProbPct = Number((Number(risk.risk_score) * 100).toFixed(1));
    adverseClass = backendPosClass || metricsPosClass || null;
  } else if (
    metricsPosClass &&
    probs &&
    probs[metricsPosClass] !== undefined &&
    Number.isFinite(Number(probs[metricsPosClass])) &&
    risk?.is_mapped !== false &&
    (classes.length <= 2 || isAdverseClassLabel(metricsPosClass))
  ) {
    adverseClass = String(metricsPosClass);
    riskProbPct = Number((Number(probs[metricsPosClass]) * 100).toFixed(1));
  } else if (probs && risk?.is_mapped !== false) {
    const matchedKey = Object.keys(probs).find((k) => isAdverseClassLabel(k));
    if (matchedKey && Number.isFinite(Number(probs[matchedKey]))) {
      adverseClass = String(matchedKey);
      riskProbPct = Number((Number(probs[matchedKey]) * 100).toFixed(1));
    }
  }

  return {
    riskProbPct,
    certaintyPct,
    adverseClass,
    winningClass,
  };
}

export function formatExactNumericalPrediction(rawVal) {
  if (rawVal === undefined || rawVal === null || rawVal === "") return "N/A";
  const num = Number(rawVal);
  if (!Number.isFinite(num)) return String(rawVal);
  return formatIndianNumber(Number(num.toFixed(4)), { maxFractionDigits: 4 });
}

function inferClientColumnSchema(headers, previewRows) {
  if (!Array.isArray(headers) || headers.length === 0) return [];
  const rows = Array.isArray(previewRows) ? previewRows : [];
  return headers.map((col, colIdx) => {
    const nonEmpty = [];
    const numVals = [];
    rows.forEach((row) => {
      const raw = Array.isArray(row) ? row[colIdx] : row?.[col];
      const str = String(raw ?? "").trim();
      if (str !== "" && str.toLowerCase() !== "na" && str.toLowerCase() !== "null") {
        nonEmpty.push(str);
        const n = Number(str);
        if (!Number.isNaN(n) && Number.isFinite(n)) {
          numVals.push(n);
        }
      }
    });
    const isNum = nonEmpty.length > 0 && numVals.length / nonEmpty.length >= 0.8;
    if (isNum && numVals.length > 0) {
      const sorted = [...numVals].sort((a, b) => a - b);
      const minV = sorted[0];
      const maxV = sorted[sorted.length - 1];
      const medV = sorted[Math.floor(0.5 * (sorted.length - 1))];
      const isInt = sorted.every((v) => Math.abs(v - Math.round(v)) < 1e-6);
      return {
        name: col,
        type: "numerical",
        is_integer: isInt,
        default_value: isInt ? Math.round(medV) : Number(medV.toFixed(2)),
        min: isInt ? Math.round(minV) : Number(minV.toFixed(2)),
        max: isInt ? Math.round(maxV) : Number(maxV.toFixed(2)),
        median: isInt ? Math.round(medV) : Number(medV.toFixed(2)),
        missing_count: rows.length - nonEmpty.length,
      };
    }
    const counts = {};
    nonEmpty.forEach((s) => {
      counts[s] = (counts[s] || 0) + 1;
    });
    const options = Object.keys(counts).sort((a, b) => counts[b] - counts[a]);
    return {
      name: col,
      type: "categorical",
      default_value: options[0] || "",
      options,
      unique_count: options.length,
      missing_count: rows.length - nonEmpty.length,
    };
  });
}

function syncCustomInputDefaults(preserveExisting = false) {
  const nextRecord = {};
  const headers = state.csvMeta?.headers || [];
  const schemaByCol = {};
  (state.columnSchema || []).forEach((s) => {
    schemaByCol[s.name] = s;
  });

  headers.forEach((col) => {
    if (col === state.targetColumn) return;
    if (
      preserveExisting &&
      state.customInputRecord &&
      state.customInputRecord[col] !== undefined &&
      state.customInputRecord[col] !== ""
    ) {
      nextRecord[col] = state.customInputRecord[col];
    } else if (schemaByCol[col] && schemaByCol[col].default_value !== undefined) {
      nextRecord[col] = schemaByCol[col].default_value;
    } else {
      const firstRow = state.csvMeta?.previewRows?.[0];
      if (firstRow) {
        const idx = headers.indexOf(col);
        nextRecord[col] = Array.isArray(firstRow) ? firstRow[idx] : firstRow[col];
      } else {
        nextRecord[col] = "";
      }
    }
  });
  state.customInputRecord = nextRecord;
}

function loadSampleRowIntoCustomInput(rowIndex) {
  const headers = state.csvMeta?.headers || [];
  const row = state.csvMeta?.previewRows?.[rowIndex];
  if (!row) return;
  const nextRecord = {};
  headers.forEach((col, idx) => {
    if (col === state.targetColumn) return;
    const raw = Array.isArray(row) ? row[idx] : row[col];
    const num = Number(raw);
    nextRecord[col] =
      raw !== "" && raw !== null && !Number.isNaN(num) && String(raw).trim() !== ""
        ? num
        : raw ?? "";
  });
  state.customInputRecord = nextRecord;
}

function formatIsoDate(isoStr) {
  return formatIndianDateTime(isoStr);
}

const MODEL_CATALOG_BY_TASK = {
  classification: [
    {
      id: "logistic_regression",
      modelName: "L2_Logistic_Regression",
      label: "L2 Logistic Regression (Default Baseline)",
      family: "linear",
      explainerLabel: "LinearExplainer",
    },
    {
      id: "random_forest",
      modelName: "Random_Forest_Classifier",
      label: "Random Forest Classifier",
      family: "tree",
      explainerLabel: "TreeExplainer",
    },
    {
      id: "gradient_boosting",
      modelName: "Gradient_Boosting_Classifier",
      label: "Gradient Boosting Classifier",
      family: "tree",
      explainerLabel: "TreeExplainer",
    },
  ],
  regression: [
    {
      id: "ridge_regression",
      modelName: "Ridge_Linear_Regression",
      label: "Ridge Regression (Default Baseline)",
      family: "linear",
      explainerLabel: "LinearExplainer",
    },
    {
      id: "random_forest",
      modelName: "Random_Forest_Regressor",
      label: "Random Forest Regressor",
      family: "tree",
      explainerLabel: "TreeExplainer",
    },
    {
      id: "gradient_boosting",
      modelName: "Gradient_Boosting_Regressor",
      label: "Gradient Boosting Regressor",
      family: "tree",
      explainerLabel: "TreeExplainer",
    },
  ],
};

function resolveEffectiveTaskType() {
  if (state.taskType === "classification" || state.taskType === "regression") {
    return state.taskType;
  }
  const libDs = state.selectedLibraryDataset;
  if (
    libDs &&
    libDs.target_column === state.targetColumn &&
    (libDs.task_type === "classification" || libDs.task_type === "regression")
  ) {
    return libDs.task_type;
  }
  const colSpec = (state.columnSchema || []).find((s) => s.name === state.targetColumn);
  if (colSpec) {
    if (colSpec.type === "categorical") return "classification";
    if (colSpec.is_integer && Number(colSpec.unique_count || 0) <= 5) {
      return "classification";
    }
    return "regression";
  }
  return "classification";
}

function getModelsForTask(taskType) {
  return taskType === "regression"
    ? MODEL_CATALOG_BY_TASK.regression
    : MODEL_CATALOG_BY_TASK.classification;
}

function normalizeSelectedModelForTask(taskType) {
  const options = getModelsForTask(taskType);
  if (!state.selectedModelType) return options[0].id;
  const match = options.find((m) => m.id === state.selectedModelType);
  if (match) return match.id;
  state.selectedModelType = null;
  return options[0].id;
}

function formatModelDisplayName(rawName) {
  return String(rawName || "Baseline Estimator").replace(/_/g, " ");
}

function isTreeExplainabilityPayload(rOrExp, maybeR = null) {
  const r = maybeR || rOrExp;
  const exp = r?.explanation || rOrExp;
  const name = r?.model?.name || r?.model?.selected_model || exp?.model_name || "";
  return Boolean(
    r?.model?.family === "tree" ||
    exp?.method === "tree_feature_importance" ||
    exp?.shap?.explainer === "TreeExplainer" ||
    /Random_Forest|Gradient_Boosting/i.test(name)
  );
}

function syncExplainabilityMethodOnLoad(result) {
  state.xaiFallbackNotice = null;
  const restoredSector = result?.dataset_source?.sector;
  if (restoredSector) {
    state.selectedSectorForUpload = restoredSector;
  }
  if (!result || !result.explanation) {
    state.activeXaiMethod = "coefficients";
    return;
  }
  const shapMeta = result.explanation.shap;
  if (shapMeta && shapMeta.status === "ok") {
    state.activeXaiMethod = "shap";
    return;
  }
  state.activeXaiMethod = "coefficients";
  const isTree = isTreeExplainabilityPayload(result);
  const fallbackName = isTree
    ? "Tree Feature Importance (non-directional)"
    : "Standardized Coefficient-Based attribution";
  if (shapMeta && shapMeta.status === "unavailable" && shapMeta.reason) {
    state.xaiFallbackNotice = `${shapMeta.reason} Automatically showing ${fallbackName}.`;
  } else {
    state.xaiFallbackNotice = `SHAP / LIME payloads were not captured for this run; gracefully displaying ${fallbackName}.`;
  }
}

function reconstructResultFromHistoryRecord(record) {
  if (record.result) {
    return record.result;
  }
  const modelInfo = record.model_info || {};
  const datasetInfo = record.dataset_info || {};
  const primary = record.primary_prediction || {};
  const holdout = record.holdout_evaluation || {};
  const expSummary = record.explanation_summary || {};
  const factors = primary.top_factors || primary.top_contributions || [];

  const primaryPrediction = {
    row_index: primary.row_index ?? 0,
    input_features: primary.input_features || primary.input_summary || {},
    predicted_class: primary.predicted_class || primary.predicted_label || primary.predicted_value,
    predicted_value: primary.predicted_value,
    predicted_label: primary.predicted_label || String(primary.predicted_value ?? ""),
    probabilities: primary.probabilities || {},
    risk_assessment: primary.risk_assessment || {
      category: "UNKNOWN",
      color: "neutral",
    },
    top_factors: factors,
    feature_contributions: factors,
    shap_explanation: primary.shap_explanation || null,
    lime_explanation: primary.lime_explanation || null,
  };

  const sampleRows = (holdout.predictions_sample && holdout.predictions_sample.length > 0)
    ? holdout.predictions_sample
    : [primaryPrediction];

  const predictionsList = sampleRows.map((p, idx) => ({
    row_index: p.row_index ?? idx,
    input_features: p.input_features || {},
    predicted_class: p.predicted_class || p.predicted_value,
    predicted_value: p.predicted_value,
    predicted_label: String(p.predicted_class || p.predicted_value || ""),
    actual_class: p.actual_class,
    actual_value: p.actual_value,
    probabilities: p.probabilities || {},
    risk_assessment: p.risk_assessment || { category: "UNKNOWN", color: "neutral" },
    top_factors: p.top_factors || [],
    feature_contributions: p.top_factors || [],
    shap_explanation: p.shap_explanation || null,
  }));

  const inferredFamily =
    modelInfo.family ||
    (/Random_Forest|Gradient_Boosting/i.test(modelInfo.name || "") ||
    expSummary?.shap?.explainer === "TreeExplainer" ||
    expSummary?.method === "tree_feature_importance"
      ? "tree"
      : "linear");

  return {
    prediction_id: record.prediction_id,
    persisted: true,
    task_type: modelInfo.task_type || "classification",
    target_column: modelInfo.target_column || "target",
    model: {
      name: modelInfo.name || "Trained Model",
      family: inferredFamily,
      classes: modelInfo.classes || [],
    },
    dataset_source: {
      dataset_id: datasetInfo.dataset_id,
      dataset_name: datasetInfo.dataset_name || datasetInfo.filename || "Custom Dataset",
      filename: datasetInfo.filename || "dataset.csv",
      source_type: datasetInfo.source_type || "library",
      sector: record.sector || datasetInfo.sector || "Other / Custom",
      origin: datasetInfo.origin || "built_in",
      is_synthetic: Boolean(datasetInfo.is_synthetic),
    },
    primary_prediction: primaryPrediction,
    predictions: predictionsList,
    explanation: {
      method: expSummary.method || "standardized_model_coefficients",
      available_methods: expSummary.available_methods || ["standardized_model_coefficients"],
      shap: expSummary.shap || null,
      lime: expSummary.lime || null,
      feature_importances: record.feature_importances || [],
      plain_english: (record.feature_importances || []).map(
        (fi) => fi.plain_english || `${fi.feature} contributes to the model risk assessment.`
      ),
      methodological_note: "Historical prediction record restored from MongoDB database persistence.",
    },
    metrics: holdout.metrics || {},
    evaluation_details: {
      risk_distribution: holdout.risk_distribution || {},
      confusion_matrix: holdout.confusion_matrix || null,
      roc_curve: holdout.roc_curve || null,
      pr_curve: holdout.pr_curve || null,
      calibration_bins: holdout.calibration_bins || [],
      scatter_sample: holdout.scatter_sample || [],
      residual_histogram: holdout.residual_histogram || [],
    },
  };
}

function formatHistoryRow(item, idx) {
  const isServerDoc = Boolean(item.prediction_id && item.model_info);
  const id = item.prediction_id || item.id || `local-${Date.now()}`;

  const dateStr = formatIsoDate(item.created_at || item.timestamp);
  const sector = item.sector || (isServerDoc ? item.dataset_info?.sector : "") || "Other / Custom";
  const datasetName = (isServerDoc ? item.dataset_info?.dataset_name : item.datasetName) || "Custom Dataset";
  const targetCol = (isServerDoc ? item.model_info?.target_column : item.targetColumn) || "target";
  const taskType = (isServerDoc ? item.model_info?.task_type : item.taskType) || "classification";
  const modelName = (isServerDoc ? item.model_info?.name : item.modelName) || "Trained Model";

  let riskAssessment = null;
  let predictedValStr = "";
  let confidenceStr = "";

  if (isServerDoc) {
    const primary = item.primary_prediction || {};
    riskAssessment = primary.risk_assessment || null;
    predictedValStr = primary.predicted_label || String(primary.predicted_value ?? "");

    if (taskType === "classification") {
      const { riskProbPct, certaintyPct } = resolveClassificationRiskAndCertainty(item, primary);
      if (riskProbPct !== null && certaintyPct !== null) {
        confidenceStr = `${riskProbPct.toFixed(1)}% risk prob · ${certaintyPct.toFixed(1)}% certainty`;
      } else if (riskProbPct !== null) {
        confidenceStr = `${riskProbPct.toFixed(1)}% risk prob`;
      } else if (certaintyPct !== null) {
        confidenceStr = `${certaintyPct.toFixed(1)}% certainty`;
      }
    } else {
      const units = primary?.risk_assessment?.units;
      const isInr = isInrMonetaryUnit(units, item.target_column);
      const numVal = isInr
        ? formatInrCurrency(primary.predicted_value)
        : formatExactNumericalPrediction(primary.predicted_value);
      predictedValStr = numVal !== "N/A" ? `Pred: ${numVal}` : "";
      const mae = item.holdout_evaluation?.metrics?.mae;
      confidenceStr =
        typeof mae === "number"
          ? `Holdout MAE: ${
              isInr
                ? formatInrCurrency(mae)
                : formatIndianNumber(Number(mae.toFixed(2)), { minFractionDigits: 2, maxFractionDigits: 2 })
            }`
          : "Continuous (No %)";
    }
  } else {
    const primary = item.result?.primary_prediction;
    riskAssessment = primary?.risk_assessment || { category: item.riskCategory || "COMPLETED", color: "neutral" };
    predictedValStr = primary?.predicted_label || String(primary?.predicted_value ?? "");
    if (taskType === "classification") {
      const { riskProbPct, certaintyPct } = resolveClassificationRiskAndCertainty(item.result || item, primary);
      if (riskProbPct !== null && certaintyPct !== null) {
        confidenceStr = `${riskProbPct.toFixed(1)}% risk prob · ${certaintyPct.toFixed(1)}% certainty`;
      } else if (riskProbPct !== null) {
        confidenceStr = `${riskProbPct.toFixed(1)}% risk prob`;
      } else if (certaintyPct !== null) {
        confidenceStr = `${certaintyPct.toFixed(1)}% certainty`;
      }
    } else {
      const units = primary?.risk_assessment?.units;
      const isInr = isInrMonetaryUnit(units, item.targetCol || item.result?.target_column);
      const numVal = isInr
        ? formatInrCurrency(primary?.predicted_value)
        : formatExactNumericalPrediction(primary?.predicted_value);
      predictedValStr = numVal !== "N/A" ? `Pred: ${numVal}` : "";
      const mae = item.result?.metrics?.mae;
      confidenceStr =
        typeof mae === "number"
          ? `Holdout MAE: ${
              isInr
                ? formatInrCurrency(mae)
                : formatIndianNumber(Number(mae.toFixed(2)), { minFractionDigits: 2, maxFractionDigits: 2 })
            }`
          : "Continuous (No %)";
    }
  }

  const isPersisted = isServerDoc || item.persisted === true;

  return {
    id,
    dateStr,
    sector,
    datasetName,
    targetCol,
    taskType,
    modelName,
    riskAssessment,
    predictedValStr,
    confidenceStr,
    isPersisted,
    rawItem: item,
  };
}

async function loadHistoryFromServer({ page = state.historyPage, sector = state.historySectorFilter } = {}) {
  if (!state.authUser) {
    state.historyLoading = false;
    return;
  }
  state.historyLoading = true;
  state.historyError = null;
  state.historyPage = page;
  state.historySectorFilter = sector;
  if (state.activeView === "history") {
    render();
  }

  try {
    const res = await fetchPredictionHistory({
      page,
      limit: state.historyLimit,
      sector: sector === "All" ? "" : sector,
    });
    state.serverHistory = res.items || [];
    state.historyTotalCount = res.meta?.total ?? res.items.length;
    state.historyTotalPages = res.meta?.pages ?? Math.max(1, Math.ceil(state.historyTotalCount / state.historyLimit));
    state.historySource = "server";
    state.historyLoading = false;
    state.historyError = null;
  } catch (err) {
    console.warn("[XRisk] Server history fetch failed, activating offline fallback:", err);
    state.historySource = "offline";
    state.historyLoading = false;
    state.historyError = err.message || "Failed to load history from server.";

    let local = state.runHistory || [];
    if (sector && sector !== "All") {
      local = local.filter((item) => (item.sector || "").toLowerCase() === sector.toLowerCase());
    }
    state.historyTotalCount = local.length;
    state.historyTotalPages = Math.max(1, Math.ceil(local.length / state.historyLimit));
    const start = (page - 1) * state.historyLimit;
    state.serverHistory = local.slice(start, start + state.historyLimit);
  }
  if (state.activeView === "history") {
    render();
  }
}

async function handleRestoreHistory(predictionId) {
  state.uiError = null;
  try {
    const localEntry = (state.runHistory || []).find(
      (e) => (e.prediction_id || e.id) === predictionId
    );
    if (localEntry && localEntry.result) {
      state.result = localEntry.result;
      state.selectedInstanceIndex = -1;
      syncExplainabilityMethodOnLoad(state.result);
      state.activeView = "explainability";
      window.scrollTo({ top: 0, behavior: "smooth" });
      render();
      return;
    }

    const serverDoc = await fetchPredictionHistoryRecord(predictionId);
    if (!serverDoc) {
      throw new Error(`Prediction record '${predictionId}' not found on server.`);
    }
    state.result = reconstructResultFromHistoryRecord(serverDoc);
    state.selectedInstanceIndex = -1;
    syncExplainabilityMethodOnLoad(state.result);
    state.activeView = "explainability";
    window.scrollTo({ top: 0, behavior: "smooth" });
    render();
  } catch (err) {
    state.uiError = {
      title: "History Restoration Error",
      message: err.message || "Unable to restore selected prediction into Explainability Studio.",
    };
    render();
  }
}

async function handleConfirmDelete() {
  if (!state.pendingDeleteTarget) return;
  state.isDeletingHistory = true;
  state.uiError = null;
  render();

  const target = state.pendingDeleteTarget;
  try {
    if (target.type === "single") {
      if (state.historySource === "server") {
        await deletePredictionHistoryRecord(target.id);
      }
      state.runHistory = (state.runHistory || []).filter(
        (item) => (item.prediction_id || item.id) !== target.id
      );
    } else if (target.type === "clear") {
      if (state.historySource === "server") {
        await clearPredictionHistory({
          sector: target.sector === "All" ? "" : target.sector,
        });
      }
      if (target.sector === "All") {
        state.runHistory = [];
      } else {
        state.runHistory = (state.runHistory || []).filter(
          (item) => (item.sector || "").toLowerCase() !== target.sector.toLowerCase()
        );
      }
    }

    state.pendingDeleteTarget = null;
    state.isDeletingHistory = false;
    await loadHistoryFromServer({ page: 1, sector: state.historySectorFilter });
  } catch (err) {
    state.isDeletingHistory = false;
    state.pendingDeleteTarget = null;
    state.uiError = {
      title: "History Deletion Failed",
      message: err.message || "An error occurred while deleting prediction history.",
    };
    render();
  }
}

function recordRunInHistory(apiResponse, label, sectorLabel) {
  const primaryMetric =
    apiResponse.task_type === "classification"
      ? `Acc: ${((apiResponse.metrics?.accuracy || 0) * 100).toFixed(1)}% | F1: ${(
          (apiResponse.metrics?.f1_macro || 0) * 100
        ).toFixed(1)}%${
          apiResponse.metrics?.roc_auc !== undefined
            ? ` | AUC: ${Number(apiResponse.metrics.roc_auc).toFixed(3)}`
            : ""
        }`
      : `R²: ${Number(apiResponse.metrics?.r2 || 0).toFixed(4)} | RMSE: ${Number(
          apiResponse.metrics?.rmse || 0
        ).toFixed(4)}`;

  const predId = apiResponse.prediction_id || `run-${Date.now()}`;
  const isPersisted = Boolean(apiResponse.persisted);

  // Kept strictly in-memory for the active authenticated session (never persisted to localStorage)
  const entry = {
    id: predId,
    prediction_id: predId,
    persisted: isPersisted,
    timestamp: new Date().toISOString(),
    created_at: new Date().toISOString(),
    datasetName: label,
    sector: sectorLabel,
    targetColumn: apiResponse.target_column,
    taskType: apiResponse.task_type,
    modelName: apiResponse.model?.selected_model || apiResponse.model?.name || "baseline",
    primaryMetric,
    riskCategory: apiResponse.primary_prediction?.risk_assessment?.category || "",
    result: apiResponse,
  };

  state.runHistory = [
    entry,
    ...state.runHistory.filter((e) => (e.prediction_id || e.id) !== predId),
  ].slice(0, 50);

  saveUiPrefs({ preferredSector: sectorLabel });

  // Sync with authenticated server history
  if (state.authUser && (state.historySource === "server" || isPersisted)) {
    loadHistoryFromServer({ page: 1, sector: state.historySectorFilter }).catch(() => {});
  }
}

function clearSessionWorkspaceState() {
  state.authUser = null;
  state.runHistory = [];
  state.serverHistory = [];
  state.libraryDatasets = [];
  state.selectedLibraryDataset = null;
  state.result = null;
  state.benchmarkResult = null;
  state.isBenchmarking = false;
  state.benchmarkError = null;
  state.selectedModelType = null;
  state.customInputRecord = {};
  state.file = null;
  state.csvUrl = "";
  state.csvMeta = null;
  state.columnSchema = [];
  state.targetColumn = "";
  state.historyTotalCount = 0;
  state.historyTotalPages = 1;
  state.pendingDeleteTarget = null;
  state.uiError = null;
}

async function handleAuthSubmit({ mode, name, email, password }) {
  state.authLoading = true;
  state.authError = null;
  state.authNotice = null;
  render();
  try {
    const authRes =
      mode === "register"
        ? await registerAccount({ name, email, password })
        : await loginAccount({ email, password });
    state.authUser = authRes?.user || null;
    state.authLoading = false;
    state.authError = null;
    state.authNotice = null;
    if (state.activeView === "auth") {
      state.activeView = state.pendingPostAuthView || "workspace";
    }
    state.pendingPostAuthView = null;
    persistActiveViewSession(state.activeView);
    render();
    await Promise.all([
      loadLibraryCatalog(),
      loadHistoryFromServer({ page: 1, sector: "All" }),
    ]);
  } catch (err) {
    state.authLoading = false;
    state.authError = err.message || "Authentication failed. Please check your credentials.";
    render();
  }
}

async function handleLogout() {
  await logoutAccount();
  clearAuthToken();
  clearActiveViewSession();
  clearSessionWorkspaceState();
  state.pendingPostAuthView = null;
  state.authError = null;
  state.authNotice = "You have been signed out securely.";
  state.activeView = "auth";
  render();
}

async function verifyInitialSession() {
  const token = getAuthToken();
  if (!token) {
    clearActiveViewSession();
    clearSessionWorkspaceState();
    return;
  }
  state.authChecking = true;
  render();
  try {
    const data = await fetchCurrentUser();
    state.authUser = data?.user || null;
    state.authChecking = false;
    if (state.authUser && state.activeView === "auth") {
      state.activeView = state.pendingPostAuthView || readActiveViewSession() || "workspace";
      state.pendingPostAuthView = null;
    }
    if (state.authUser && state.activeView !== "landing" && state.activeView !== "auth") {
      persistActiveViewSession(state.activeView);
    }
    render();
    if (state.authUser) {
      await Promise.all([
        loadLibraryCatalog(),
        loadHistoryFromServer({ page: 1, sector: "All" }),
      ]);
    }
  } catch (_err) {
    clearAuthToken();
    clearActiveViewSession();
    clearSessionWorkspaceState();
    state.authChecking = false;
    render();
  }
}

async function checkHealth() {
  try {
    state.healthError = null;
    render();
    state.healthStatus = await fetchBackendHealth();
  } catch (err) {
    state.healthStatus = null;
    state.healthError = err.message || "Backend health check failed.";
  }
  render();
}

async function loadLibraryCatalog() {
  try {
    state.isLoadingLibrary = true;
    render();
    const data = await fetchDatasetLibrary();
    state.libraryDatasets = data.datasets || [];
    state.sectorsCatalog = data.sectors || [];
    if (
      !state.selectedLibraryDataset &&
      state.libraryDatasets.length > 0 &&
      !state.file &&
      !state.csvUrl
    ) {
      const defaultDs =
        state.libraryDatasets.find(
          (d) => d.sector === (state.selectedSectorForUpload || "Healthcare")
        ) || state.libraryDatasets[0];
      if (defaultDs) {
        await handleUseDataset(defaultDs.id, false, false);
        return;
      }
    }
  } catch (_err) {
    // Non-blocking if backend is not yet started
  } finally {
    state.isLoadingLibrary = false;
    render();
  }
}

function handleLocalFile(selectedFile) {
  if (!selectedFile) return;
  state.uiError = null;
  state.importSuccessMsg = null;
  state.result = null;

  if (!selectedFile.name.toLowerCase().endsWith(".csv")) {
    state.file = null;
    state.csvMeta = null;
    state.targetColumn = "";
    state.uiError = {
      title: "Invalid File Format",
      message: "Please select a valid '.csv' file.",
    };
    render();
    return;
  }

  if (selectedFile.size > MAX_UPLOAD_BYTES) {
    state.file = null;
    state.csvMeta = null;
    state.targetColumn = "";
    state.uiError = {
      title: "File Too Large",
      message: "Selected CSV file exceeds the 25 MB maximum upload limit.",
    };
    render();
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
      state.sourceMode = "upload";
      state.selectedLibraryDataset = null;
      state.selectedModelType = null;
      state.file = selectedFile;
      state.csvMeta = meta;
      state.targetColumn = meta.headers[meta.headers.length - 1] || "";
      state.columnSchema = inferClientColumnSchema(meta.headers, meta.previewRows);
      syncCustomInputDefaults(false);
      if (!state.importName) {
        state.importName = selectedFile.name.replace(/\.csv$/i, "").replace(/[_-]+/g, " ");
      }
    } catch (parseErr) {
      state.file = null;
      state.csvMeta = null;
      state.targetColumn = "";
      state.uiError = {
        title: "CSV Validation Error",
        message: parseErr.message || "Unable to read CSV headers.",
      };
    }
    render();
  };
  reader.readAsText(selectedFile);
}

async function handleFetchUrlPreview() {
  state.uiError = null;
  state.importSuccessMsg = null;
  state.result = null;

  if (!state.csvUrl.trim()) {
    state.uiError = {
      title: "Missing CSV URL",
      message: "Enter a public HTTP/HTTPS URL pointing to a raw CSV file.",
    };
    render();
    return;
  }

  state.isFetchingUrl = true;
  render();
  try {
    const preview = await previewCsvFromUrl(state.csvUrl.trim());
    state.sourceMode = "url";
    state.file = null;
    state.selectedLibraryDataset = null;
    state.csvMeta = {
      headers: preview.headers,
      rowCount: preview.row_count,
      previewRows: preview.preview_rows,
      filename: preview.filename,
      sourceUrl: preview.url,
    };
    state.targetColumn =
      preview.suggested_target ||
      preview.headers[preview.headers.length - 1] ||
      "";
    state.columnSchema = inferClientColumnSchema(
      preview.headers,
      preview.preview_rows
    );
    syncCustomInputDefaults(false);
    if (!state.importName && preview.filename) {
      state.importName = preview.filename.replace(/\.csv$/i, "").replace(/[_-]+/g, " ");
    }
  } catch (err) {
    state.csvMeta = null;
    state.targetColumn = "";
    state.uiError = {
      title: err.code ? `URL Import Error (${err.code})` : "URL Import Error",
      message: err.message,
      details: err.details || null,
    };
  } finally {
    state.isFetchingUrl = false;
    render();
  }
}

async function handlePersistDatasetToLibrary() {
  state.uiError = null;
  state.importSuccessMsg = null;

  const datasetName =
    state.importName.trim() ||
    (state.file ? state.file.name.replace(/\.csv$/i, "") : "Imported Dataset");

  state.isSavingImport = true;
  render();
  try {
    const created = await importDatasetToLibrary({
      file: state.sourceMode === "upload" ? state.file : null,
      csvUrl: state.sourceMode === "url" ? state.csvUrl.trim() : "",
      name: datasetName,
      sector: state.selectedSectorForUpload,
      description: state.importDescription.trim(),
      targetColumn: state.targetColumn,
      taskType: state.taskType,
    });
    await loadLibraryCatalog();
    state.selectedLibraryDataset = created;
    state.sourceMode = "library";
    state.columnSchema =
      created.column_schema ||
      inferClientColumnSchema(created.headers, created.preview_rows);
    syncCustomInputDefaults(true);
    state.importSuccessMsg = `Dataset "${created.name}" was saved to the ${created.sector} sector in the Dataset Library and is ready for prediction.`;
  } catch (err) {
    state.uiError = {
      title: "Dataset Library Import Error",
      message: err.message,
      details: err.details || null,
    };
  } finally {
    state.isSavingImport = false;
    render();
  }
}

async function handleDeleteDataset(datasetId) {
  state.uiError = null;
  state.libraryNoticeMsg = null;
  try {
    const deleted = await deleteDatasetFromLibrary(datasetId);
    if (state.selectedLibraryDataset?.id === datasetId) {
      state.selectedLibraryDataset = null;
      state.csvMeta = null;
      state.columnSchema = [];
      state.customInputRecord = {};
    }
    if (state.previewModalDataset?.id === datasetId) {
      state.previewModalDataset = null;
    }
    await loadLibraryCatalog();
    state.libraryNoticeMsg = `Removed imported dataset "${deleted.name}" from the Dataset Library.`;
    render();
  } catch (err) {
    state.uiError = {
      title: "Dataset Removal Error",
      message: err.message,
      details: err.details || null,
    };
    render();
  }
}

async function handlePreviewLibraryDataset(datasetId) {
  state.uiError = null;
  try {
    const details = await fetchDatasetById(datasetId);
    state.previewModalDataset = details;
    render();
  } catch (err) {
    state.uiError = {
      title: "Dataset Preview Error",
      message: err.message,
    };
    render();
  }
}

async function handleUseDataset(datasetId, runImmediately = false, gotoStep2 = false) {
  state.uiError = null;
  state.importSuccessMsg = null;
  state.previewModalDataset = null;
  state.result = null;
  try {
    const details = await fetchDatasetById(datasetId);
    state.sourceMode = "library";
    state.file = null;
    state.csvUrl = "";
    state.selectedLibraryDataset = details;
    state.selectedSectorForUpload = details.sector || "Healthcare";
    state.csvMeta = {
      headers: details.headers,
      rowCount: details.row_count,
      previewRows: details.preview_rows,
      filename: details.filename,
    };
    state.targetColumn = details.target_column;
    state.taskType = details.task_type || "auto";
    state.selectedModelType = null;
    state.columnSchema =
      details.column_schema ||
      inferClientColumnSchema(details.headers, details.preview_rows);
    syncCustomInputDefaults(false);
    state.activeView = "workspace";
    state.wizardStep = gotoStep2 ? 2 : 1;
    render();

    if (runImmediately) {
      await executePrediction();
    }
  } catch (err) {
    state.uiError = {
      title: "Dataset Library Error",
      message: err.message,
      details: err.details || null,
    };
    render();
  }
}

async function executePrediction() {
  state.uiError = null;
  if (!state.targetColumn) {
    state.uiError = {
      title: "Missing Target Column",
      message: "Please select a target column to predict.",
    };
    render();
    return;
  }

  state.isSubmitting = true;
  render();
  try {
    const effectiveTask = resolveEffectiveTaskType();
    const activeModelKey = normalizeSelectedModelForTask(effectiveTask);
    const isBaselineDefault =
      activeModelKey === "logistic_regression" || activeModelKey === "ridge_regression";
    const data = await runPredictionRequest({
      file: state.sourceMode === "upload" ? state.file : null,
      csvUrl: state.sourceMode === "url" ? state.csvUrl.trim() : "",
      datasetId:
        state.sourceMode === "library" && state.selectedLibraryDataset
          ? state.selectedLibraryDataset.id
          : "",
      sector: state.selectedSectorForUpload,
      targetColumn: state.targetColumn,
      taskType: state.taskType,
      modelType: state.selectedModelType && !isBaselineDefault ? state.selectedModelType : "",
      testSize: state.testSize,
      maxPredictions: state.maxPredictions,
      inputRecord: state.customInputRecord,
    });
    state.result = data;
    state.selectedInstanceIndex = -1; // Default to custom input record (primary_prediction)
    syncExplainabilityMethodOnLoad(data);
    state.wizardStep = 3; // Advance to STEP 3: GET PREDICTION

    const label =
      state.sourceMode === "library" && state.selectedLibraryDataset
        ? state.selectedLibraryDataset.name
        : state.sourceMode === "upload" && state.file
        ? state.file.name
        : state.csvMeta?.filename || "Remote URL CSV";
    const sectorLabel =
      state.sourceMode === "library" && state.selectedLibraryDataset
        ? state.selectedLibraryDataset.sector
        : state.selectedSectorForUpload || "Other / Custom";
    recordRunInHistory(data, label, sectorLabel);
  } catch (err) {
    state.result = null;
    state.uiError = {
      title: err.code ? `Error (${err.code})` : "Prediction Error",
      message: err.message,
      details: err.details || null,
    };
  } finally {
    state.isSubmitting = false;
    render();
  }
}

async function executeBenchmark(overrideCtx = null) {
  if (state.isBenchmarking) return;
  state.benchmarkError = null;
  state.uiError = null;

  let ctx = overrideCtx && overrideCtx.isReady !== false ? overrideCtx : null;
  if (!ctx || !ctx.targetColumn) {
    if (state.targetColumn && state.csvMeta) {
      ctx = {
        file: state.sourceMode === "upload" ? state.file : null,
        csvUrl: state.sourceMode === "url" ? state.csvUrl.trim() : "",
        datasetId:
          state.sourceMode === "library" && state.selectedLibraryDataset
            ? state.selectedLibraryDataset.id
            : "",
        sector: state.selectedSectorForUpload,
        targetColumn: state.targetColumn,
        taskType: state.taskType,
      };
    } else {
      const fallbackDs = state.selectedLibraryDataset || state.libraryDatasets[0];
      if (fallbackDs) {
        ctx = {
          file: null,
          csvUrl: "",
          datasetId: fallbackDs.id,
          sector: fallbackDs.sector,
          targetColumn: fallbackDs.target_column,
          taskType: fallbackDs.task_type || "auto",
        };
      } else {
        state.benchmarkError = {
          title: "Dataset Required",
          message: "Select a dataset and target column before running a benchmark.",
        };
        render();
        return;
      }
    }
  }

  state.isBenchmarking = true;
  render();
  try {
    const data = await runModelBenchmarkRequest({
      file: ctx.file || null,
      csvUrl: ctx.csvUrl || "",
      datasetId: ctx.datasetId || "",
      sector: ctx.sector || state.selectedSectorForUpload,
      targetColumn: ctx.targetColumn,
      taskType: ctx.taskType || "auto",
      testSize: state.testSize,
      randomSeed: Number(state.benchmarkRandomSeed) || 42,
      cvFolds: Number(state.benchmarkCvFolds) || 5,
      enableCv: true,
    });
    state.benchmarkResult = data;
    state.benchmarkMetricKey = data.task_type === "regression" ? "r2" : "f1_macro";
  } catch (err) {
    state.benchmarkError = {
      title: err.code ? `Benchmark Error (${err.code})` : "Benchmark Failed",
      message: err.message || "Unable to complete model benchmark.",
      details: err.details || null,
    };
  } finally {
    state.isBenchmarking = false;
    render();
  }
}

/* =========================================================================
   LANDING PAGE VIEW
   ========================================================================= */
function renderLandingView() {
  const isOnline = state.healthStatus && state.healthStatus.status === "ok";
  const totalDatasets = state.libraryDatasets.length || 12;

  const floatingSectorPills = ALL_12_SECTORS.slice(0, 8)
    .map((sec) => {
      const info = SECTOR_INFO[sec] || SECTOR_INFO["Other / Custom"];
      return `
        <button type="button" class="xr-floating-sector-pill" data-landing-sector="${escapeHtml(sec)}">
          ${info.icon}
          <span>${escapeHtml(sec)}</span>
        </button>
      `;
    })
    .join("");

  const sectorShowcaseCards = ALL_12_SECTORS.map((sec) => {
    const info = SECTOR_INFO[sec] || SECTOR_INFO["Other / Custom"];
    const count = state.libraryDatasets.filter((d) => d.sector === sec).length || 1;
    return `
      <button type="button" class="xr-sector-tile" data-landing-sector="${escapeHtml(sec)}">
        <div class="xr-sector-tile-top">
          ${info.icon}
          <span class="xr-origin-badge xr-origin-builtin">${count} Dataset${count > 1 ? "s" : ""}</span>
        </div>
        <div class="xr-sector-tile-name">${escapeHtml(sec)}</div>
        <div class="xr-sector-tile-desc">${escapeHtml(info.tasks)}</div>
      </button>
    `;
  }).join("");

  return `
    <div class="xr-landing">
      <!-- Top Navigation Bar matching Screen 1 -->
      <header class="xr-landing-nav">
        <div class="xr-landing-nav-inner">
          <button type="button" class="xr-brand" data-nav-view="landing">
            ${SHIELD_LOGO_SVG}
            <div class="xr-brand-text">
              <span class="xr-brand-name">XRisk</span>
              <span class="xr-brand-tag">Explainable ML Framework</span>
            </div>
          </button>

          <nav class="xr-landing-links" aria-label="Main Navigation">
            <button type="button" class="xr-landing-link xr-landing-link-active" data-nav-view="landing">Home</button>
            <button type="button" class="xr-landing-link" data-nav-view="dashboard">Dashboard</button>
            <button type="button" class="xr-landing-link" data-nav-view="workspace">Predict</button>
            <button type="button" class="xr-landing-link" data-nav-view="explainability">Insights</button>
            <button type="button" class="xr-landing-link" data-nav-view="benchmark">Benchmark</button>
            <button type="button" class="xr-landing-link" data-nav-view="history">History</button>
            <button type="button" class="xr-landing-link" data-nav-view="about">About</button>
          </nav>

          <div class="xr-status-cluster">
            ${
              state.authUser
                ? `
                  <span class="xr-user-pill" title="${escapeHtml(state.authUser.email || "")}">
                    <span>👤</span>
                    <span>${escapeHtml(state.authUser.name || state.authUser.email || "Analyst")}</span>
                  </span>
                  <button type="button" id="xr-landing-logout-btn" class="xr-btn-secondary xr-btn-sm">
                    Sign Out
                  </button>
                `
                : `
                  <button type="button" class="xr-btn-secondary xr-btn-sm" data-nav-view="auth">
                    Sign In
                  </button>
                `
            }
            <button type="button" class="xr-btn-royal xr-btn-sm" data-nav-view="workspace">
              ${NAV_ICONS.workspace}
              <span>Predict Risk</span>
            </button>
          </div>
        </div>
      </header>

      <!-- Screen 1: Hero Section -->
      <section class="xr-landing-hero">
        <div class="xr-landing-hero-inner">
          <div>
            <h1 class="xr-landing-h1">
              An Explainable Machine Learning Framework for Reliable Risk Prediction
            </h1>
            <div class="xr-landing-subhead">
              Predict. Understand. Decide with Confidence.
            </div>
            <p class="xr-landing-lead">
              A general-purpose AI/ML framework to predict risk across multiple sectors with transparent and explainable insights.
            </p>

            <div class="xr-landing-cta-row">
              <button type="button" class="xr-btn-royal" data-nav-view="workspace">
                <span>Get Started</span>
                <span>→</span>
              </button>
              <button type="button" class="xr-btn-secondary" id="xr-watch-demo-btn">
                <span>▶</span>
                <span>Watch Demo</span>
              </button>
            </div>

            <!-- 4 Feature Cards (Screen 1) -->
            <div class="xr-proto-feature-cards">
              <div class="xr-proto-feature-card">
                <span class="xr-proto-feature-icon xr-icon-green">
                  <svg class="xr-icon-svg" viewBox="0 0 24 24"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>
                </span>
                <span class="xr-proto-feature-text">Accurate Predictions</span>
              </div>
              <div class="xr-proto-feature-card">
                <span class="xr-proto-feature-icon xr-icon-purple">
                  <svg class="xr-icon-svg" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
                </span>
                <span class="xr-proto-feature-text">Explainable AI (Why?)</span>
              </div>
              <div class="xr-proto-feature-card">
                <span class="xr-proto-feature-icon xr-icon-blue">
                  <svg class="xr-icon-svg" viewBox="0 0 24 24"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>
                </span>
                <span class="xr-proto-feature-text">Sector Independent</span>
              </div>
              <div class="xr-proto-feature-card">
                <span class="xr-proto-feature-icon xr-icon-cyan">
                  <svg class="xr-icon-svg" viewBox="0 0 24 24"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>
                </span>
                <span class="xr-proto-feature-text">Reliable Decisions</span>
              </div>
            </div>
          </div>

          <!-- Right Hero Tech Illustration Card -->
          <div class="xr-hero-visual-card" aria-label="Risk Analytics Illustration">
            <div class="xr-laptop-graphic-box">
              <div class="xr-laptop-screen">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.75rem">
                  <div style="display:flex;align-items:center;gap:0.5rem">
                    <span style="width:8px;height:8px;border-radius:50%;background:#ef4444"></span>
                    <span style="width:8px;height:8px;border-radius:50%;background:#f59e0b"></span>
                    <span style="width:8px;height:8px;border-radius:50%;background:#10b981"></span>
                    <span style="font-size:0.72rem;font-weight:700;color:var(--xr-muted);margin-left:0.35rem">XRisk Risk Analytics Engine</span>
                  </div>
                  <span class="xr-pill xr-pill-ok" style="font-size:0.68rem;padding:0.15rem 0.45rem">
                    ● ${isOnline ? "API Online" : "Ready"}
                  </span>
                </div>

                <div class="xr-laptop-chart-row">
                  <svg class="xr-svg-chart" viewBox="0 0 260 110" style="max-height:110px">
                    <defs>
                      <linearGradient id="xr-chart-grad" x1="0%" y1="0%" x2="0%" y2="100%">
                        <stop offset="0%" stop-color="#E11D48" stop-opacity="0.45"/>
                        <stop offset="100%" stop-color="#8b5cf6" stop-opacity="0.0"/>
                      </linearGradient>
                    </defs>
                    <polyline fill="none" stroke="rgba(0, 242, 254, 0.15)" stroke-width="1" stroke-dasharray="3 3" points="20,20 250,20"/>
                    <polyline fill="none" stroke="rgba(0, 242, 254, 0.15)" stroke-width="1" stroke-dasharray="3 3" points="20,55 250,55"/>
                    <polyline fill="none" stroke="rgba(0, 242, 254, 0.15)" stroke-width="1" stroke-dasharray="3 3" points="20,90 250,90"/>
                    <polygon fill="url(#xr-chart-grad)" points="20,90 20,78 60,65 100,72 140,45 180,50 220,25 250,30 250,90"/>
                    <polyline fill="none" stroke="#FB7185" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" points="20,78 60,65 100,72 140,45 180,50 220,25 250,30"/>
                    <circle cx="220" cy="25" r="4" fill="#FB7185"/>
                  </svg>
                  <div class="xr-laptop-shield-3d" title="Verified Reliable AI Shield">
                    <svg viewBox="0 0 24 24" width="28" height="28" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>
                  </div>
                </div>

                <div style="display:flex;justify-content:space-between;align-items:center;margin-top:0.6rem;font-size:0.75rem;color:var(--xr-muted)">
                  <span>Sample Confidence: <strong>92.4% (Illustrative)</strong></span>
                  <span style="color:#16a34a;font-weight:700">✓ Low Risk State</span>
                </div>
              </div>

              <div class="xr-floating-sector-cloud">
                ${floatingSectorPills}
                <button type="button" class="xr-floating-sector-pill" data-nav-view="library" style="background:var(--xr-primary-light);color:var(--xr-primary);border-color:var(--xr-primary-border)">
                  <span>and more...</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      </section>

      <!-- 12 Supported Sectors Section -->
      <section class="xr-card" style="max-width:1280px;width:100%;margin:2.5rem auto;padding:2rem">
        <div class="xr-card-header">
          <div>
            <h2 class="xr-card-title">12 Industry Sectors &amp; Benchmark Risk Models</h2>
            <p class="xr-card-desc">Click any sector to open the 3-step risk prediction wizard with that domain's dataset preloaded.</p>
          </div>
          <button type="button" class="xr-btn-royal xr-btn-sm" data-nav-view="workspace">
            Launch Wizard →
          </button>
        </div>
        <div class="xr-sector-explorer-grid">
          ${sectorShowcaseCards}
        </div>
      </section>

      <!-- Interactive Demo Modal -->
      ${
        state.showDemoModal
          ? `
          <div class="xr-modal-backdrop" id="xr-demo-backdrop">
            <div class="xr-modal-content" style="max-width: 680px">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:1.25rem;border-bottom:1px solid var(--xr-border);padding-bottom:0.75rem">
                <div style="display:flex;align-items:center;gap:0.6rem">
                  ${SHIELD_LOGO_SVG}
                  <h3 style="margin:0;font-size:1.2rem;font-weight:800;color:var(--xr-text-navy)">Interactive Platform Walkthrough</h3>
                </div>
                <button type="button" class="xr-btn-ghost" id="xr-close-demo-modal">✕ Close</button>
              </div>

              <p style="font-size:0.92rem;color:var(--xr-text-secondary);margin-bottom:1.5rem">
                XRisk provides a seamless 3-step explainable risk prediction workflow across 12 industry sectors:
              </p>

              <div style="display:flex;flex-direction:column;gap:1rem;margin-bottom:1.75rem">
                <div style="display:flex;gap:0.85rem;align-items:flex-start;background:var(--xr-surface-alt);padding:0.85rem 1rem;border-radius:8px">
                  <span class="xr-wizard-step-circle" style="background:var(--xr-primary);color:#fff">1</span>
                  <div>
                    <strong style="color:var(--xr-text-navy);font-size:0.92rem">Step 1: Select Sector &amp; Ingest Data</strong>
                    <div style="font-size:0.82rem;color:var(--xr-muted);margin-top:0.2rem">Choose from 12 built-in benchmarks, upload your own CSV file, or fetch a remote CSV via URL.</div>
                  </div>
                </div>

                <div style="display:flex;gap:0.85rem;align-items:flex-start;background:var(--xr-surface-alt);padding:0.85rem 1rem;border-radius:8px">
                  <span class="xr-wizard-step-circle" style="background:var(--xr-primary);color:#fff">2</span>
                  <div>
                    <strong style="color:var(--xr-text-navy);font-size:0.92rem">Step 2: Dynamic Schema Input Form</strong>
                    <div style="font-size:0.82rem;color:var(--xr-muted);margin-top:0.2rem">Enter individual record attributes into clean two-column numeric and dropdown inputs generated directly from the dataset.</div>
                  </div>
                </div>

                <div style="display:flex;gap:0.85rem;align-items:flex-start;background:var(--xr-surface-alt);padding:0.85rem 1rem;border-radius:8px">
                  <span class="xr-wizard-step-circle" style="background:var(--xr-primary);color:#fff">3</span>
                  <div>
                    <strong style="color:var(--xr-text-navy);font-size:0.92rem">Step 3: Get Prediction &amp; Transparent Explanations</strong>
                    <div style="font-size:0.82rem;color:var(--xr-muted);margin-top:0.2rem">Inspect 4-color semantic risk ratings (No/Low/Moderate/High), prediction confidence, probability distributions, and directional feature attributions.</div>
                  </div>
                </div>
              </div>

              <div style="display:flex;justify-content:flex-end;gap:0.75rem">
                <button type="button" class="xr-btn-secondary" id="xr-close-demo-modal-btn">Dismiss</button>
                <button type="button" class="xr-btn-royal" id="xr-launch-demo-btn">
                  Launch Interactive Demo (Finance Credit Risk) →
                </button>
              </div>
            </div>
          </div>
        `
          : ""
      }

      <footer class="xr-footer">
        <span>XRisk — An Explainable Machine Learning Framework for Reliable Risk Prediction (12 Industry Sectors)</span>
        <span>© 2026 XRisk • Final Year Major Project • CSM (AI &amp; ML)</span>
      </footer>
    </div>
  `;
}


function renderSidebar() {
  const isOnline = state.healthStatus && state.healthStatus.status === "ok";
  const navItems = [
    { id: "dashboard", label: "Dashboard", icon: NAV_ICONS.dashboard },
    { id: "workspace", label: "Predict Risk", icon: NAV_ICONS.workspace },
    { id: "explainability", label: "Insights", icon: NAV_ICONS.explainability },
    { id: "benchmark", label: "Benchmark", icon: NAV_ICONS.benchmark },
    { id: "history", label: "History", icon: NAV_ICONS.history },
    { id: "about", label: "About", icon: NAV_ICONS.about },
  ];

  return `
    <aside class="xr-sidebar" aria-label="Main application navigation">
      <div class="xr-sidebar-top">
        <button type="button" class="xr-brand" data-nav-view="landing" title="Return to Home">
          ${SHIELD_LOGO_SVG}
          <div class="xr-brand-text">
            <span class="xr-brand-name">XRisk</span>
            <span class="xr-brand-tag">Explainable Risk AI</span>
          </div>
        </button>

        <div style="margin-top: 1.25rem">
          <nav class="xr-sidebar-nav">
            ${navItems
              .map(
                (item) => `
              <button
                type="button"
                class="xr-side-link ${
                  state.activeView === item.id || (item.id === "explainability" && state.activeView === "insights")
                    ? "xr-side-link-active"
                    : ""
                }"
                data-nav-view="${item.id}"
              >
                <span class="xr-side-link-left">
                  ${item.icon}
                  <span>${escapeHtml(item.label)}</span>
                </span>
              </button>
            `
              )
              .join("")}
          </nav>
        </div>
      </div>

      <div class="xr-sidebar-footer">
        <!-- Sidebar Assistant Mini Bar -->
        <div class="xr-side-assistant-bar" style="margin-bottom:0.85rem;padding:0.65rem 0.75rem;background:rgba(6,11,25,0.7);border:1px solid rgba(0,242,254,0.25);border-radius:8px">
          <div style="display:flex;align-items:center;gap:0.5rem">
            <div style="width:32px;height:32px;min-width:32px;border-radius:50%;border:1.5px solid ${getActiveAssistant(state).theme};overflow:hidden">
              <img src="${getActiveAssistant(state).image || `/assets/assistants/${getActiveAssistant(state).id}.jpg`}" alt="${escapeHtml(getActiveAssistant(state).name)}" style="width:100%;height:100%;object-fit:cover" onerror="this.style.display='none'; if(this.nextElementSibling) this.nextElementSibling.style.display='block';" />
              <div style="display:none;width:100%;height:100%">${getActiveAssistant(state).avatarSvg}</div>
            </div>
            <div style="flex:1;min-width:0">
              <div style="font-size:0.78rem;font-weight:700;color:#f8fafc;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escapeHtml(getActiveAssistant(state).name)}</div>
              <div style="font-size:0.68rem;color:${getActiveAssistant(state).theme};font-family:'JetBrains Mono',monospace">${escapeHtml(getActiveAssistant(state).sector)}</div>
            </div>
          </div>
          <button type="button" id="xr-open-assistant-modal" style="margin-top:0.5rem;width:100%;font-size:0.72rem;font-weight:600;padding:0.25rem 0.5rem;background:rgba(225,29,72,0.12);border:1px solid rgba(225,29,72,0.35);color:#FB7185;border-radius:4px;cursor:pointer">
            12 AI Assistants ❯
          </button>
        </div>

        <div class="xr-sidebar-status-box">
          <div class="xr-status-row">
            <span>Framework</span>
            <strong style="color: var(--xr-primary)">12 Sectors</strong>
          </div>
          <div class="xr-status-row">
            <span>ML Engine</span>
            <strong style="color: ${isOnline ? "#16a34a" : "#dc2626"}">
              ${isOnline ? "Online" : "Standby"}
            </strong>
          </div>
        </div>
        <div style="text-align: center; color: var(--xr-muted); font-size: 0.72rem;">
          © 2026 XRisk • Final Year Project
        </div>
      </div>
    </aside>
  `;
}

function renderTopBar() {
  const isOnline = state.healthStatus && state.healthStatus.status === "ok";
  const pageMeta = PAGE_METADATA[state.activeView] || PAGE_METADATA.dashboard;

  return `
    <header class="xr-topbar">
      <div class="xr-topbar-left">
        <h1 class="xr-page-title">${escapeHtml(pageMeta.title)}</h1>
        <p class="xr-page-subtitle">${escapeHtml(pageMeta.subtitle)}</p>
      </div>

      <div class="xr-status-cluster">
        <span class="xr-pill ${
          isOnline ? "xr-pill-ok" : state.healthError ? "xr-pill-err" : "xr-pill-warn"
        }">
          <span class="xr-dot"></span>
          API: ${isOnline ? "Online" : state.healthError ? "Offline" : "Checking"}
        </span>
        ${
          state.authUser
            ? `
              <span class="xr-user-pill" title="${escapeHtml(state.authUser.email || "")}">
                <span>👤</span>
                <span>${escapeHtml(state.authUser.name || state.authUser.email || "Analyst")}</span>
              </span>
              <button type="button" id="xr-logout-btn" class="xr-btn-secondary xr-btn-sm">
                Sign Out
              </button>
            `
            : `
              <button type="button" id="xr-open-auth-btn" class="xr-btn-secondary xr-btn-sm">
                Sign In
              </button>
            `
        }
        <button type="button" class="xr-btn-royal xr-btn-sm" data-nav-view="workspace">
          ${NAV_ICONS.workspace}
          <span>Predict Risk</span>
        </button>
      </div>
    </header>
  `;
}

function renderAuthView() {
  const isRegister = state.authMode === "register";
  return `
    <section class="xr-auth-card" aria-label="Authentication">
      <div style="text-align:center;margin-bottom:1.25rem">
        <div style="display:inline-flex;align-items:center;justify-content:center;margin-bottom:0.5rem">
          ${SHIELD_LOGO_SVG}
        </div>
        <h2 style="margin:0;color:#FFF1F2;font-size:1.35rem;font-weight:800">
          ${isRegister ? "Create XRisk Account" : "Sign In to XRisk"}
        </h2>
        <p style="margin:0.35rem 0 0 0;font-size:0.84rem;color:#B9A5AB">
          Access protected prediction pipelines, custom datasets, and your private MongoDB history.
        </p>
      </div>

      <div class="xr-auth-tabs" role="tablist">
        <button type="button" class="xr-auth-tab ${!isRegister ? "active" : ""}" data-auth-mode="login">
          Sign In
        </button>
        <button type="button" class="xr-auth-tab ${isRegister ? "active" : ""}" data-auth-mode="register">
          Register
        </button>
      </div>

      ${
        state.authNotice
          ? `<div class="xr-alert xr-alert-warn" role="status" style="margin-bottom:1rem;font-size:0.84rem">
               <div>${escapeHtml(state.authNotice)}</div>
             </div>`
          : ""
      }

      ${
        state.authError
          ? `<div class="xr-alert xr-alert-error" role="alert" style="margin-bottom:1rem;font-size:0.84rem">
               <div>${escapeHtml(state.authError)}</div>
             </div>`
          : ""
      }

      <form id="xr-auth-form">
        ${
          isRegister
            ? `
              <div class="xr-auth-field">
                <label class="xr-auth-label" for="xr-auth-name">Full Name</label>
                <input
                  id="xr-auth-name"
                  name="name"
                  type="text"
                  required
                  maxlength="100"
                  autocomplete="name"
                  placeholder="Dr. Ananya Sharma"
                  class="xr-auth-input"
                />
              </div>
            `
            : ""
        }

        <div class="xr-auth-field">
          <label class="xr-auth-label" for="xr-auth-email">Work / Academic Email</label>
          <input
            id="xr-auth-email"
            name="email"
            type="email"
            required
            autocomplete="email"
            placeholder="ananya.sharma@xrisk-india.in"
            class="xr-auth-input"
          />
        </div>

        <div class="xr-auth-field">
          <label class="xr-auth-label" for="xr-auth-password">Password ${isRegister ? "(min 8 chars, letters + numbers)" : ""}</label>
          <input
            id="xr-auth-password"
            name="password"
            type="password"
            required
            minlength="8"
            autocomplete="${isRegister ? "new-password" : "current-password"}"
            placeholder="••••••••"
            class="xr-auth-input"
          />
        </div>

        <button
          type="submit"
          class="xr-btn-royal"
          style="width:100%;margin-top:0.5rem;justify-content:center"
          ${state.authLoading ? "disabled" : ""}
        >
          ${
            state.authLoading
              ? "Authenticating..."
              : isRegister
              ? "Create Account & Sign In →"
              : "Sign In Securely →"
          }
        </button>
      </form>
    </section>
  `;
}


function renderDashboardView() {
  const latestRun = state.runHistory[0] || null;
  const builtInCount =
    state.libraryDatasets.filter((d) => d.origin === "built_in").length || 12;
  const userImportedCount = state.libraryDatasets.filter(
    (d) => d.origin !== "built_in"
  ).length;
  const displaySectors =
    state.libraryDatasets.length > 0
      ? state.libraryDatasets.slice(0, 12)
      : ALL_12_SECTORS.map((sec) => {
          const isReg = sec === "Environment & Climate" || sec === "Energy";
          return {
            id: sec.toLowerCase().replace(/[^a-z0-9]+/g, "_"),
            name: `${sec} Risk Benchmark`,
            sector: sec,
            task_type: isReg ? "regression" : "classification",
            row_count: 1000,
            column_count: 12,
            target_column:
              sec === "Healthcare"
                ? "readmitted_30d"
                : sec === "Finance & Banking"
                ? "loan_default"
                : sec === "Cybersecurity"
                ? "threat_level"
                : isReg
                ? "risk_index"
                : "risk_status",
            origin: "built_in",
          };
        });

  return `
    <!-- 1. Visually Impressive Executive Command Header -->
    <section class="xr-dash-exec-header">
      <div class="xr-dash-exec-info">
        <div class="xr-dash-badge-row">
          <span class="xr-cyber-badge">
            <svg class="xr-icon-svg" viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>
            Enterprise Console
          </span>
          <span class="xr-pill xr-pill-ok" style="font-size:0.72rem;padding:0.18rem 0.55rem">
            ● On-Demand Tabular Telemetry
          </span>
        </div>
        <h2 class="xr-dash-exec-title">
          Executive Overview &amp; Cross-Sector Risk Intelligence
        </h2>
        <p class="xr-dash-exec-desc">
          Centralized AI risk monitoring and benchmark prediction platform. Evaluation metrics and standardized feature attributions are computed strictly from verified dataset runs with zero-leakage train-split preprocessing.
        </p>
        <div class="xr-dash-telemetry-chips">
          <span class="xr-dash-chip">
            <span>Framework:</span>
            <strong>12 Specialized Sectors</strong>
          </span>
          <span class="xr-dash-chip">
            <span>Preprocessing:</span>
            <strong>Zero Leakage (Split-Only)</strong>
          </span>
          <span class="xr-dash-chip">
            <span>ML Baseline:</span>
            <strong>L2 Logistic &amp; Ridge Regression</strong>
          </span>
          <span class="xr-dash-chip">
            <span>Explainability:</span>
            <strong>Standardized Feature Coefficients</strong>
          </span>
        </div>
      </div>

      <div class="xr-dash-exec-actions">
        <button type="button" class="xr-btn-royal" data-nav-view="workspace">
          <span>Launch Prediction Wizard</span>
          <span>→</span>
        </button>
        <button type="button" class="xr-btn-secondary" id="xr-hero-upload-btn">
          <svg class="xr-icon-svg" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
          <span>Upload CSV</span>
        </button>
        <button type="button" class="xr-btn-secondary" data-nav-view="library">
          ${NAV_ICONS.library}
          <span>Explore 12 Sectors</span>
        </button>
      </div>
    </section>

    <!-- Executive Sector AI Assistant Companion -->
    ${renderAssistantHUD(state, false)}

    <!-- 2. Attractive KPI Cards for Prediction Statistics -->
    <section class="xr-dash-kpi-grid" aria-label="Prediction statistics and platform metrics">
      <div class="xr-dash-kpi-card">
        <div class="xr-dash-kpi-top">
          <span class="xr-dash-kpi-title">Session Predictions</span>
          <div class="xr-dash-kpi-icon">
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>
          </div>
        </div>
        <div class="xr-dash-kpi-value">${state.runHistory.length}</div>
        <div class="xr-dash-kpi-meta">
          <span style="color:#FB7185;font-weight:700">● Live Session</span>
          <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${
            latestRun
              ? escapeHtml(latestRun.datasetName) + " (" + escapeHtml(latestRun.sector) + ")"
              : "Awaiting first run in current session"
          }</span>
        </div>
      </div>

      <div class="xr-dash-kpi-card">
        <div class="xr-dash-kpi-top">
          <span class="xr-dash-kpi-title">Domain Coverage</span>
          <div class="xr-dash-kpi-icon">
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>
          </div>
        </div>
        <div class="xr-dash-kpi-value">12 / 12</div>
        <div class="xr-dash-kpi-meta">
          <span style="color:#34d399;font-weight:700">✓ 12 Verified Sectors</span>
          <span>11 Industry + Custom Tabular</span>
        </div>
      </div>

      <div class="xr-dash-kpi-card">
        <div class="xr-dash-kpi-top">
          <span class="xr-dash-kpi-title">Curated Benchmarks</span>
          <div class="xr-dash-kpi-icon">
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>
          </div>
        </div>
        <div class="xr-dash-kpi-value">${builtInCount + userImportedCount} Datasets</div>
        <div class="xr-dash-kpi-meta">
          <span style="color:#38bdf8;font-weight:700">${builtInCount} Built-in</span>
          <span>• ${userImportedCount} User Imported CSVs</span>
        </div>
      </div>

      <div class="xr-dash-kpi-card">
        <div class="xr-dash-kpi-top">
          <span class="xr-dash-kpi-title">Latest Holdout Quality</span>
          <div class="xr-dash-kpi-icon">
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>
          </div>
        </div>
        <div class="xr-dash-kpi-value">${
          latestRun ? escapeHtml(latestRun.taskType.toUpperCase()) : "BASELINE"
        }</div>
        <div class="xr-dash-kpi-meta">
          <span style="color:${latestRun ? "#34d399" : "#a855f7"};font-weight:700">
            ${latestRun ? "Evaluated" : "Benchmark Baseline"}
          </span>
          <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${
            latestRun
              ? escapeHtml(latestRun.primaryMetric)
              : "Unbiased 80/20 Holdout Verification"
          }</span>
        </div>
      </div>
    </section>

    <!-- 3. Interactive Visualizations (Sample & Benchmark Labeled) -->
    <section class="xr-dash-viz-grid">
      <!-- Visual A: Cross-Sector Risk Exposure Index -->
      <div class="xr-dash-viz-card">
        <div class="xr-dash-viz-header">
          <div>
            <h3 class="xr-dash-viz-title">Cross-Sector Risk Exposure Distribution</h3>
            <p class="xr-dash-viz-sub">Relative risk severity and vulnerability indices across priority mission sectors</p>
          </div>
          <span class="xr-sample-tag">Sample Telemetry / Benchmark Baseline</span>
        </div>

        <div class="xr-sector-bars">
          <div class="xr-sector-bar-item">
            <div class="xr-sector-bar-meta">
              <span class="xr-sector-bar-name">
                <span style="color:#f43f5e">●</span> Cybersecurity — Critical Anomaly &amp; Breach Index
              </span>
              <span class="xr-sector-bar-val" style="color:#f43f5e">89.4% (High)</span>
            </div>
            <div class="xr-bar-track">
              <div class="xr-bar-fill" style="width:89.4%;background:linear-gradient(90deg, #f43f5e, #fb7185)"></div>
            </div>
          </div>

          <div class="xr-sector-bar-item">
            <div class="xr-sector-bar-meta">
              <span class="xr-sector-bar-name">
                <span style="color:#f97316">●</span> Finance &amp; Banking — Credit Default &amp; Capital Exposure
              </span>
              <span class="xr-sector-bar-val" style="color:#f97316">76.2% (Moderate)</span>
            </div>
            <div class="xr-bar-track">
              <div class="xr-bar-fill" style="width:76.2%;background:linear-gradient(90deg, #f97316, #fb923c)"></div>
            </div>
          </div>

          <div class="xr-sector-bar-item">
            <div class="xr-sector-bar-meta">
              <span class="xr-sector-bar-name">
                <span style="color:#f59e0b">●</span> Energy &amp; Grid — Peak Consumption Stress Anomaly
              </span>
              <span class="xr-sector-bar-val" style="color:#f59e0b">61.8% (Moderate)</span>
            </div>
            <div class="xr-bar-track">
              <div class="xr-bar-fill" style="width:61.8%;background:linear-gradient(90deg, #f59e0b, #fde047)"></div>
            </div>
          </div>

          <div class="xr-sector-bar-item">
            <div class="xr-sector-bar-meta">
              <span class="xr-sector-bar-name">
                <span style="color:#38bdf8">●</span> Healthcare — 30-Day Hospital Readmission Friction
              </span>
              <span class="xr-sector-bar-val" style="color:#38bdf8">38.5% (Low)</span>
            </div>
            <div class="xr-bar-track">
              <div class="xr-bar-fill" style="width:38.5%;background:linear-gradient(90deg, #0284c7, #38bdf8)"></div>
            </div>
          </div>

          <div class="xr-sector-bar-item">
            <div class="xr-sector-bar-meta">
              <span class="xr-sector-bar-name">
                <span style="color:#10b981">●</span> Logistics — Freight Transit &amp; Delay Vulnerability
              </span>
              <span class="xr-sector-bar-val" style="color:#10b981">24.7% (Low)</span>
            </div>
            <div class="xr-bar-track">
              <div class="xr-bar-fill" style="width:24.7%;background:linear-gradient(90deg, #059669, #34d399)"></div>
            </div>
          </div>

          <div class="xr-sector-bar-item">
            <div class="xr-sector-bar-meta">
              <span class="xr-sector-bar-name">
                <span style="color:#10b981">●</span> Manufacturing — Unplanned Equipment Downtime
              </span>
              <span class="xr-sector-bar-val" style="color:#10b981">18.2% (Minimal)</span>
            </div>
            <div class="xr-bar-track">
              <div class="xr-bar-fill" style="width:18.2%;background:linear-gradient(90deg, #10b981, #6ee7b7)"></div>
            </div>
          </div>
        </div>
      </div>

      <!-- Visual B: 4-Tier Semantic Risk Mapping Framework -->
      <div class="xr-dash-viz-card">
        <div class="xr-dash-viz-header">
          <div>
            <h3 class="xr-dash-viz-title">4-Tier Semantic Risk Mapping</h3>
            <p class="xr-dash-viz-sub">Decision thresholds and 4-tier risk classification framework</p>
          </div>
          <span class="xr-sample-tag">Configured Risk Thresholds</span>
        </div>

        <div class="xr-tier-stack">
          <div class="xr-tier-card xr-tier-minimal">
            <div class="xr-tier-left">
              <div class="xr-tier-dot" style="background:#16a34a;box-shadow:0 0 10px #16a34a"></div>
              <div>
                <div class="xr-tier-name">✓ Tier 1: No Risk</div>
                <div class="xr-tier-desc">Normal baseline operating envelope • No action needed</div>
              </div>
            </div>
            <div class="xr-tier-score" style="color:#16a34a">&lt; 20%</div>
          </div>

          <div class="xr-tier-card xr-tier-low">
            <div class="xr-tier-left">
              <div class="xr-tier-dot" style="background:#eab308;box-shadow:0 0 10px #eab308"></div>
              <div>
                <div class="xr-tier-name">◐ Tier 2: Low Risk</div>
                <div class="xr-tier-desc">Acceptable exposure • Standard telemetry tracking</div>
              </div>
            </div>
            <div class="xr-tier-score" style="color:#eab308">20% – 45%</div>
          </div>

          <div class="xr-tier-card xr-tier-moderate">
            <div class="xr-tier-left">
              <div class="xr-tier-dot" style="background:#f97316;box-shadow:0 0 10px #f97316"></div>
              <div>
                <div class="xr-tier-name">▲ Tier 3: Moderate Risk</div>
                <div class="xr-tier-desc">Elevated vulnerability • Recommends analyst review</div>
              </div>
            </div>
            <div class="xr-tier-score" style="color:#f97316">45% – 70%</div>
          </div>

          <div class="xr-tier-card xr-tier-critical">
            <div class="xr-tier-left">
              <div class="xr-tier-dot" style="background:#dc2626;box-shadow:0 0 12px #dc2626"></div>
              <div>
                <div class="xr-tier-name">◆ Tier 4: High Risk</div>
                <div class="xr-tier-desc">Elevated threat / adverse outcome • Mitigation recommended</div>
              </div>
            </div>
            <div class="xr-tier-score" style="color:#ef4444">≥ 70%</div>
          </div>
        </div>

        <div style="margin-top:1.1rem;padding-top:0.85rem;border-top:1px solid rgba(255,255,255,0.08);display:flex;justify-content:space-between;align-items:center;font-size:0.78rem;color:var(--xr-muted)">
          <span>XAI Decision Basis: <strong>Standardized Feature Coefficients (Linear)</strong></span>
          <button type="button" class="xr-btn-outline-light xr-btn-sm" data-nav-view="explainability">
            Open Explainability Insights →
          </button>
        </div>
      </div>
    </section>

    <!-- 4. High-Density 12-Sector Dataset & Model Explorer -->
    <section class="xr-dash-sector-section">
      <div class="xr-dash-sector-header">
        <div>
          <div class="xr-dash-badge-row">
            <span class="xr-cyber-badge">Curated Multi-Domain Benchmarks</span>
            <span class="xr-origin-badge xr-origin-builtin">12 Industry Domains</span>
          </div>
          <h2 class="xr-card-title" style="font-size:1.35rem">
            12-Sector Dataset &amp; Risk Model Matrix
          </h2>
          <p class="xr-card-desc">
            Each sector provides curated benchmark datasets and supports custom CSV uploads with automatic column schema inference.
          </p>
        </div>

        <div style="display:flex;gap:0.75rem;align-items:center">
          <button type="button" class="xr-btn-secondary xr-btn-sm" data-nav-view="library">
            ${NAV_ICONS.library}
            <span>Open Dataset Studio</span>
          </button>
          <button type="button" class="xr-btn-royal xr-btn-sm" data-nav-view="workspace">
            <span>Launch Wizard →</span>
          </button>
        </div>
      </div>

      <div class="xr-dash-sector-grid">
        ${displaySectors
          .map((ds) => {
            const secInfo = SECTOR_INFO[ds.sector] || SECTOR_INFO["Other / Custom"];
            return `
              <article class="xr-dash-sector-card">
                <div class="xr-dash-sector-top">
                  <div class="xr-dash-sector-icon">
                    ${secInfo.icon}
                  </div>
                  <div class="xr-dash-sector-details">
                    <h4 class="xr-dash-sector-title" title="${escapeHtml(ds.name)}">${escapeHtml(ds.name)}</h4>
                    <div class="xr-dash-sector-task">
                      <span class="xr-sector-tag">${escapeHtml(ds.sector)}</span>
                      <span class="xr-task-tag ${
                        ds.task_type === "classification" ? "xr-task-cls" : "xr-task-reg"
                      }">
                        ${escapeHtml(ds.task_type)}
                      </span>
                    </div>
                  </div>
                </div>

                <div class="xr-dash-sector-chips">
                  <span class="xr-sector-chip">Rows: <strong>${formatIndianNumber(ds.row_count, { maxFractionDigits: 0 })}</strong></span>
                  <span class="xr-sector-chip">Cols: <strong>${ds.column_count}</strong></span>
                  <span class="xr-sector-chip" style="overflow:hidden;text-overflow:ellipsis;max-width:180px;white-space:nowrap" title="Target: ${escapeHtml(ds.target_column)}">
                    Target: <code>${escapeHtml(ds.target_column)}</code>
                  </span>
                </div>

                <div class="xr-dash-sector-actions">
                  <button
                    type="button"
                    class="xr-btn-secondary xr-btn-sm"
                    data-use-dataset="${escapeHtml(ds.id)}"
                  >
                    Configure
                  </button>
                  <button
                    type="button"
                    class="xr-btn-primary xr-btn-sm"
                    data-run-dataset="${escapeHtml(ds.id)}"
                  >
                    Run Prediction →
                  </button>
                </div>
              </article>
            `;
          })
          .join("")}
      </div>
    </section>
  `;
}

/* =========================================================================
   C. 12-SECTOR DATASET LIBRARY & UNIFIED IMPORT STUDIO
   ========================================================================= */
function renderDatasetLibraryView() {
  const q = state.searchQuery.trim().toLowerCase();
  let filtered = state.libraryDatasets.filter((ds) => {
    const matchesSector =
      state.selectedSectorFilter === "All" ||
      ds.sector.toLowerCase() === state.selectedSectorFilter.toLowerCase();
    const matchesTask =
      state.selectedTaskFilter === "All" ||
      ds.task_type.toLowerCase() === state.selectedTaskFilter.toLowerCase();
    const matchesOrigin =
      state.selectedOriginFilter === "All" ||
      (ds.origin || "built_in") === state.selectedOriginFilter;
    const matchesQuery =
      !q ||
      ds.name.toLowerCase().includes(q) ||
      ds.sector.toLowerCase().includes(q) ||
      ds.description.toLowerCase().includes(q) ||
      ds.target_column.toLowerCase().includes(q);
    return matchesSector && matchesTask && matchesOrigin && matchesQuery;
  });

  if (state.sortBy === "name") {
    filtered = [...filtered].sort((a, b) => a.name.localeCompare(b.name));
  } else if (state.sortBy === "rows") {
    filtered = [...filtered].sort((a, b) => (b.row_count || 0) - (a.row_count || 0));
  } else {
    filtered = [...filtered].sort((a, b) => a.sector.localeCompare(b.sector));
  }

  const sectorTilesHtml = [
    `<button type="button" class="xr-sector-tile ${
      state.selectedSectorFilter === "All" ? "xr-sector-tile-active" : ""
    }" data-sector-filter="All">
      <div class="xr-sector-tile-top">
        ${NAV_ICONS.library}
        <span class="xr-origin-badge xr-origin-builtin">${state.libraryDatasets.length} Total</span>
      </div>
      <div class="xr-sector-tile-name">All 12 Sectors</div>
      <div class="xr-sector-tile-desc">View all built-in benchmarks and user-imported datasets</div>
    </button>`,
    ...ALL_12_SECTORS.map((secName) => {
      const info = SECTOR_INFO[secName] || SECTOR_INFO["Other / Custom"];
      const count = state.libraryDatasets.filter((d) => d.sector === secName).length;
      const isActive = state.selectedSectorFilter === secName;
      return `
        <button
          type="button"
          class="xr-sector-tile ${isActive ? "xr-sector-tile-active" : ""}"
          data-sector-filter="${escapeHtml(secName)}"
        >
          <div class="xr-sector-tile-top">
            ${info.icon}
            <span class="xr-origin-badge xr-origin-builtin">${count} Dataset${
        count === 1 ? "" : "s"
      }</span>
          </div>
          <div class="xr-sector-tile-name">${escapeHtml(secName)}</div>
          <div class="xr-sector-tile-desc">${escapeHtml(info.tasks)}</div>
        </button>
      `;
    }),
  ].join("");

  const previewModalHtml = state.previewModalDataset
    ? `
      <div class="xr-card" style="border: 2px solid var(--xr-teal-600); background: #f8fdfa; margin-bottom: 1.25rem">
        <div class="xr-card-header">
          <div>
            <span class="xr-sector-tag">${escapeHtml(
              state.previewModalDataset.sector
            )}</span>
            <h3 class="xr-card-title" style="margin-top:0.35rem">
              Dataset Preview: ${escapeHtml(state.previewModalDataset.name)}
            </h3>
            <p class="xr-card-desc">
              ${escapeHtml(state.previewModalDataset.description)} —
              <strong>${formatIndianNumber(state.previewModalDataset.row_count, { maxFractionDigits: 0 })} rows</strong>,
              <strong>${state.previewModalDataset.column_count} columns</strong>,
              Suggested Target: <code>${escapeHtml(
                state.previewModalDataset.target_column
              )}</code> (${escapeHtml(state.previewModalDataset.task_type)})
            </p>
          </div>
          <div style="display:flex;gap:0.5rem">
            <button
              type="button"
              class="xr-btn-primary xr-btn-sm"
              data-use-dataset="${escapeHtml(state.previewModalDataset.id)}"
            >
              Load into Prediction Workflow →
            </button>
            <button
              type="button"
              class="xr-btn-secondary xr-btn-sm"
              id="xr-close-preview-modal"
            >
              Close Preview
            </button>
          </div>
        </div>
        <div class="xr-table-wrap">
          <table class="xr-table xr-table-compact">
            <thead>
              <tr>
                ${(state.previewModalDataset.headers || [])
                  .map(
                    (h) =>
                      `<th class="${
                        h === state.previewModalDataset.target_column
                          ? "xr-th-target"
                          : ""
                      }">${escapeHtml(h)}${
                        h === state.previewModalDataset.target_column
                          ? " (Target)"
                          : ""
                      }</th>`
                  )
                  .join("")}
              </tr>
            </thead>
            <tbody>
              ${(state.previewModalDataset.preview_rows || [])
                .map(
                  (row) => `
                  <tr>
                    ${(state.previewModalDataset.headers || [])
                      .map(
                        (h) =>
                          `<td class="${
                            h === state.previewModalDataset.target_column
                              ? "xr-td-target"
                              : ""
                          }">${escapeHtml(row[h] ?? "")}</td>`
                      )
                      .join("")}
                  </tr>
                `
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>
    `
    : "";

  const cardsHtml = state.isLoadingLibrary
    ? `<div class="xr-loading-banner"><div class="xr-spinner"></div><span>Loading 12-sector dataset catalog...</span></div>`
    : filtered.length === 0
    ? `<div class="xr-empty-state">
        <p>No datasets match your active filters.</p>
        <button type="button" class="xr-btn-secondary xr-btn-sm" id="xr-reset-lib-filters">Reset Filters</button>
       </div>`
    : `<div class="xr-library-grid">
        ${filtered
          .map((ds) => {
            const isSelected = state.selectedLibraryDataset?.id === ds.id;
            const origin = ds.origin || "built_in";
            const originBadgeClass =
              origin === "built_in"
                ? "xr-origin-builtin"
                : origin === "external_url"
                ? "xr-origin-url"
                : "xr-origin-uploaded";
            const originLabel =
              origin === "built_in"
                ? "Built-in Synthetic Demo"
                : origin === "external_url"
                ? "External URL Import"
                : "User Uploaded Dataset";

            return `
              <article class="xr-dataset-card ${
                isSelected ? "xr-dataset-card-active" : ""
              }">
                <div class="xr-dataset-card-top">
                  <span class="xr-sector-tag">${escapeHtml(ds.sector)}</span>
                  <div style="display:flex;gap:0.35rem;align-items:center">
                    <span class="xr-origin-badge ${originBadgeClass}">${originLabel}</span>
                    <span class="xr-task-tag ${
                      ds.task_type === "classification" ? "xr-task-cls" : "xr-task-reg"
                    }">
                      ${escapeHtml(ds.task_type)}
                    </span>
                  </div>
                </div>

                <h3 class="xr-dataset-title">${escapeHtml(ds.name)}</h3>
                <p class="xr-dataset-desc">${escapeHtml(ds.description)}</p>

                <div class="xr-dataset-stats">
                  <div><span>Rows:</span> <strong>${formatIndianNumber(ds.row_count, { maxFractionDigits: 0 })}</strong></div>
                  <div><span>Columns:</span> <strong>${ds.column_count}</strong></div>
                  <div><span>Target:</span> <code>${escapeHtml(
                    ds.target_column
                  )}</code></div>
                </div>

                <div class="xr-dataset-provenance">
                  <span><strong>Source:</strong> ${escapeHtml(ds.source)}</span>
                  <span><strong>License:</strong> ${escapeHtml(ds.license)}</span>
                </div>

                <div class="xr-dataset-actions">
                  ${
                    origin !== "built_in"
                      ? `<button
                          type="button"
                          class="xr-btn-danger-ghost"
                          data-delete-dataset="${escapeHtml(ds.id)}"
                          title="Remove this imported dataset from the library"
                        >
                          Remove
                        </button>`
                      : ""
                  }
                  <button
                    type="button"
                    class="xr-btn-ghost"
                    data-preview-dataset="${escapeHtml(ds.id)}"
                  >
                    Preview Data
                  </button>
                  <button
                    type="button"
                    class="xr-btn-secondary xr-btn-sm"
                    data-use-dataset="${escapeHtml(ds.id)}"
                  >
                    Select Data
                  </button>
                  <button
                    type="button"
                    class="xr-btn-primary xr-btn-sm"
                    data-step2-dataset="${escapeHtml(ds.id)}"
                  >
                    Enter Details →
                  </button>
                </div>
              </article>
            `;
          })
          .join("")}
      </div>`;

  return `
    ${
      state.libraryNoticeMsg
        ? `<div class="xr-alert xr-alert-ok" role="status">
            <div><strong>Library Updated:</strong> ${escapeHtml(
              state.libraryNoticeMsg
            )}</div>
           </div>`
        : ""
    }
    <section class="xr-card" aria-labelledby="sector-explorer-heading">
      <div class="xr-card-header">
        <div>
          <h2 id="sector-explorer-heading" class="xr-card-title">
            12-Sector Dataset Explorer
          </h2>
          <p class="xr-card-desc">
            Select any of the 12 domains below to filter datasets, or click "Upload Local CSV" / "Import from External URL" to persist new datasets into any sector.
          </p>
        </div>
        <div style="display:flex;gap:0.5rem;flex-wrap:wrap">
          <button
            type="button"
            class="xr-btn-primary xr-btn-sm"
            id="xr-lib-goto-upload-btn"
          >
            + Upload Local CSV to Library
          </button>
          <button
            type="button"
            class="xr-btn-secondary xr-btn-sm"
            id="xr-lib-goto-url-btn"
          >
            + Import from External URL
          </button>
        </div>
      </div>

      <div class="xr-sector-explorer-grid" role="tablist" aria-label="12 Industry Sectors">
        ${sectorTilesHtml}
      </div>

      ${previewModalHtml}

      <div class="xr-library-toolbar">
        <div style="display:flex;flex-wrap:wrap;gap:0.6rem;align-items:center">
          <label class="xr-label" for="xr-lib-task-filter">Task:</label>
          <select id="xr-lib-task-filter" class="xr-select" style="padding:0.38rem 0.65rem;font-size:0.8rem">
            <option value="All" ${state.selectedTaskFilter === "All" ? "selected" : ""}>All Tasks</option>
            <option value="classification" ${state.selectedTaskFilter === "classification" ? "selected" : ""}>Classification</option>
            <option value="regression" ${state.selectedTaskFilter === "regression" ? "selected" : ""}>Regression</option>
          </select>

          <label class="xr-label" for="xr-lib-origin-filter">Origin:</label>
          <select id="xr-lib-origin-filter" class="xr-select" style="padding:0.38rem 0.65rem;font-size:0.8rem">
            <option value="All" ${state.selectedOriginFilter === "All" ? "selected" : ""}>All Sources</option>
            <option value="built_in" ${state.selectedOriginFilter === "built_in" ? "selected" : ""}>Built-in Synthetic</option>
            <option value="uploaded" ${state.selectedOriginFilter === "uploaded" ? "selected" : ""}>User Uploaded</option>
            <option value="external_url" ${state.selectedOriginFilter === "external_url" ? "selected" : ""}>External URL</option>
          </select>

          <label class="xr-label" for="xr-lib-sort">Sort:</label>
          <select id="xr-lib-sort" class="xr-select" style="padding:0.38rem 0.65rem;font-size:0.8rem">
            <option value="sector" ${state.sortBy === "sector" ? "selected" : ""}>By Sector</option>
            <option value="name" ${state.sortBy === "name" ? "selected" : ""}>By Dataset Name</option>
            <option value="rows" ${state.sortBy === "rows" ? "selected" : ""}>By Row Count (High → Low)</option>
          </select>
        </div>

        <div class="xr-search-box">
          <input
            id="xr-library-search"
            type="search"
            placeholder="Search by name, sector, or target..."
            value="${escapeHtml(state.searchQuery)}"
            class="xr-input"
          />
        </div>
      </div>

      ${cardsHtml}
    </section>
  `;
}

/* =========================================================================
   B. PREDICT RISK WORKSPACE — SIGNATURE 3-STEP INTERACTIVE WIZARD
      STEP 1: SELECT DATA -> STEP 2: ENTER DETAILS -> STEP 3: GET PREDICTION
   ========================================================================= */
function renderWorkspaceView() {
  const headers = state.csvMeta ? state.csvMeta.headers : [];
  const hasReadyDataset = Boolean(
    state.csvMeta &&
      ((state.sourceMode === "upload" && state.file) ||
        (state.sourceMode === "url" && state.csvUrl.trim()) ||
        (state.sourceMode === "library" && state.selectedLibraryDataset))
  );

  let activeStep = state.wizardStep || 1;
  if (activeStep === 2 && !hasReadyDataset) {
    activeStep = 1;
  }
  if (activeStep === 3 && !state.result) {
    activeStep = hasReadyDataset ? 2 : 1;
  }

  const activeSector =
    state.sourceMode === "library" && state.selectedLibraryDataset
      ? state.selectedLibraryDataset.sector
      : state.selectedSectorForUpload || "Healthcare";

  const activeDatasetLabel =
    state.sourceMode === "library" && state.selectedLibraryDataset
      ? `${state.selectedLibraryDataset.name} (${state.selectedLibraryDataset.sector})`
      : state.sourceMode === "upload" && state.file
      ? `${state.file.name} (${state.selectedSectorForUpload})`
      : state.csvMeta?.filename
      ? `${state.csvMeta.filename} (${state.selectedSectorForUpload})`
      : "No dataset selected yet";

  // Top 3-Step Wizard Progress Indicator matching Prototype Screens 2, 3, 4
  const wizardHeaderHtml = `
    <div class="xr-wizard-header-card" aria-label="3-Step Prediction Progress">
      <div class="xr-wizard-progress">
        <button
          type="button"
          class="xr-wizard-step-btn ${activeStep === 1 ? "xr-wizard-step-active" : hasReadyDataset ? "xr-wizard-step-done" : ""}"
          data-wizard-step="1"
        >
          <span class="xr-wizard-step-circle">${hasReadyDataset && activeStep > 1 ? "✓" : "1"}</span>
          <span class="xr-wizard-step-text">
            <span class="xr-wizard-step-label">Select Sector</span>
            <span class="xr-wizard-step-sub">${escapeHtml(activeSector)}</span>
          </span>
        </button>

        <div class="xr-wizard-connector"></div>

        <button
          type="button"
          class="xr-wizard-step-btn ${activeStep === 2 ? "xr-wizard-step-active" : state.result ? "xr-wizard-step-done" : ""}"
          data-wizard-step="2"
          ${!hasReadyDataset ? "disabled" : ""}
        >
          <span class="xr-wizard-step-circle">${state.result && activeStep > 2 ? "✓" : "2"}</span>
          <span class="xr-wizard-step-text">
            <span class="xr-wizard-step-label">Enter Details</span>
            <span class="xr-wizard-step-sub">${hasReadyDataset ? `${Math.max(0, headers.length - 1)} Feature Inputs` : "Select dataset first"}</span>
          </span>
        </button>

        <div class="xr-wizard-connector"></div>

        <button
          type="button"
          class="xr-wizard-step-btn ${activeStep === 3 ? "xr-wizard-step-active" : state.result ? "xr-wizard-step-done" : ""}"
          data-wizard-step="3"
          ${!state.result ? "disabled" : ""}
        >
          <span class="xr-wizard-step-circle">3</span>
          <span class="xr-wizard-step-text">
            <span class="xr-wizard-step-label">Get Prediction</span>
            <span class="xr-wizard-step-sub">${state.result ? (state.result.primary_prediction?.risk_assessment?.category || "Completed") : "Awaiting input"}</span>
          </span>
        </button>
      </div>
    </div>
  `;

  const sectorOptionsHtml = ALL_12_SECTORS.map(
    (sec) =>
      `<option value="${escapeHtml(sec)}" ${state.selectedSectorForUpload === sec ? "selected" : ""}>${escapeHtml(sec)}</option>`
  ).join("");

  const previewTableHtml =
    state.csvMeta && state.csvMeta.previewRows.length > 0
      ? `
      <div style="margin-top:1.25rem">
        <div class="xr-preview-label">
          Dataset Preview: <strong>${state.csvMeta.rowCount}</strong> rows, <strong>${state.csvMeta.headers.length}</strong> columns (Target Column: <code>${escapeHtml(state.targetColumn)}</code>)
        </div>
        <div class="xr-table-wrap">
          <table class="xr-table">
            <thead>
              <tr>
                ${headers
                  .map(
                    (col) =>
                      `<th class="${col === state.targetColumn ? "xr-th-target" : ""}">${escapeHtml(col)}${col === state.targetColumn ? " (Target)" : ""}</th>`
                  )
                  .join("")}
              </tr>
            </thead>
            <tbody>
              ${state.csvMeta.previewRows
                .slice(0, 5)
                .map(
                  (row) => `
                  <tr>
                    ${headers
                      .map((col, idx) => {
                        const cellVal = Array.isArray(row) ? row[idx] : row[col];
                        return `<td class="${col === state.targetColumn ? "xr-td-target" : ""}">${escapeHtml(cellVal ?? "")}</td>`;
                      })
                      .join("")}
                  </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>
    `
      : "";

  // -------------------------------------------------------------------------
  // STEP 1 CONTENT: SELECT SECTOR / DOMAIN (MATCHING SCREEN 2)
  // -------------------------------------------------------------------------
  if (activeStep === 1) {
    const selectedSec = state.selectedSectorForUpload || "Healthcare";

    const sectorCardsHtml = ALL_12_SECTORS.map((secName) => {
      const info = SECTOR_INFO[secName] || SECTOR_INFO["Other / Custom"];
      const matchedAssistant = AI_ASSISTANTS.find((a) => a.sector === secName);
      const isSelected = selectedSec === secName;
      return `
        <button
          type="button"
          class="xr-sector-tile xr-sector-photo-card ${isSelected ? "xr-sector-tile-active" : ""}"
          data-wizard-sector-card="${escapeHtml(secName)}"
          data-sector-id="${escapeHtml(info.sectorId || "custom")}"
          aria-pressed="${isSelected ? "true" : "false"}"
        >
          <div class="xr-sector-card-media">
            <img
              src="${escapeHtml(info.image || "/assets/sectors/custom.jpg")}"
              alt="${escapeHtml(secName)} real-world industry scene"
              class="xr-sector-card-img"
              onerror="this.style.display='none'; if(this.nextElementSibling) this.nextElementSibling.style.display='flex';"
            />
            <div class="xr-sector-card-fallback" style="display:none;">
              ${info.icon}
              <span>${escapeHtml(secName)}</span>
            </div>
            <div class="xr-sector-card-scrim"></div>
            <div class="xr-sector-card-badges">
              <span class="xr-sector-card-icon-chip" aria-hidden="true">
                ${info.icon}
              </span>
              ${
                isSelected
                  ? `<span class="xr-sector-selected-pill">✓ Selected</span>`
                  : `<span class="xr-sector-task-pill">${escapeHtml(info.taskBadge || "Risk Model")}</span>`
              }
            </div>
          </div>
          <div class="xr-sector-card-body">
            <div class="xr-sector-tile-name">${escapeHtml(secName)}</div>
            <div class="xr-sector-tile-desc">${escapeHtml(info.tasks)}</div>
            <div class="xr-sector-card-footer">
              <span class="xr-sector-specialist-tag">
                Specialist: <strong>${escapeHtml(matchedAssistant ? matchedAssistant.name : "Aadhya")}</strong>
              </span>
              <span class="xr-sector-card-cta">
                ${isSelected ? "Active Domain" : "Select →"}
              </span>
            </div>
          </div>
        </button>
      `;
    }).join("");

    let step1SourceHtml = "";
    if (state.sourceMode === "upload") {
      step1SourceHtml = `
        <div style="margin-top:1rem">
          <div class="xr-field">
            <label for="csv-file-input" class="xr-label">Upload CSV File from Your Computer <span class="xr-req">*</span></label>
            <div id="xr-dropzone" class="xr-dropzone" style="background:var(--xr-surface-alt, #2B1921);border:2px dashed var(--xr-border-strong);border-radius:8px;padding:1.5rem;text-align:center;cursor:pointer">
              <input id="csv-file-input" type="file" accept=".csv,text/csv" class="xr-file-input" ${state.isSubmitting ? "disabled" : ""} />
              <div style="font-size:0.86rem;color:var(--xr-text-secondary);margin-top:0.4rem">
                Drag and drop a <code>.csv</code> file here or click to browse (UTF-8 CSV, max 25 MB).
              </div>
            </div>
            ${
              state.file && state.csvMeta
                ? `<div style="font-size:0.84rem;color:var(--xr-text-secondary);margin-top:0.5rem">
                    ✓ <strong>${escapeHtml(state.file.name)}</strong> (${state.csvMeta.rowCount} rows, ${state.csvMeta.headers.length} columns)
                  </div>`
                : ""
            }
          </div>
        </div>
      `;
    } else if (state.sourceMode === "url") {
      step1SourceHtml = `
        <div style="margin-top:1rem">
          <div class="xr-field">
            <label for="csv-url-input" class="xr-label">Import Public CSV via Direct URL <span class="xr-req">*</span></label>
            <div style="display:flex;gap:0.75rem">
              <input
                id="csv-url-input"
                type="url"
                placeholder="https://raw.githubusercontent.com/.../dataset.csv"
                value="${escapeHtml(state.csvUrl)}"
                class="xr-input"
                ${state.isFetchingUrl ? "disabled" : ""}
              />
              <button
                id="xr-fetch-url-btn"
                type="button"
                class="xr-btn-royal"
                ${!state.csvUrl.trim() || state.isFetchingUrl ? "disabled" : ""}
              >
                ${state.isFetchingUrl ? "Fetching..." : "Fetch CSV"}
              </button>
            </div>
          </div>
        </div>
      `;
    } else {
      const curDs = state.selectedLibraryDataset;
      step1SourceHtml = `
        <div style="margin-top:1rem;background:var(--xr-surface-alt);border:1px solid var(--xr-border);border-radius:8px;padding:1rem 1.25rem">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem">
            <div>
              <span class="xr-sector-tag">${escapeHtml(selectedSec)}</span>
              <strong style="margin-left:0.5rem;font-size:0.95rem;color:var(--xr-text-navy)">${escapeHtml(curDs ? curDs.name : `${selectedSec} Benchmark Dataset`)}</strong>
              <div style="font-size:0.82rem;color:var(--xr-muted);margin-top:0.25rem">
                ${escapeHtml(curDs ? curDs.description : "Pre-configured leakage-free benchmark dataset for demonstration and evaluation.")}
              </div>
            </div>
            <div style="font-size:0.82rem;color:var(--xr-text-secondary)">
              <strong>${curDs ? formatIndianNumber(curDs.row_count, { maxFractionDigits: 0 }) : 0}</strong> rows • <strong>${curDs ? curDs.column_count : 0}</strong> features • Target: <code>${escapeHtml(state.targetColumn)}</code>
            </div>
          </div>
        </div>
      `;
    }

    return `
      ${wizardHeaderHtml}
      ${renderAssistantHUD(state)}

      <section class="xr-card xr-sector-selection-section">
        <div class="xr-sector-intro-header">
          <div>
            <div class="xr-sector-heading-label">
              1. Select Sector / Domain
            </div>
            <h2 class="xr-sector-intro-title">Choose an Industry Risk Domain</h2>
            <p class="xr-card-desc xr-sector-intro-desc">
              Select from 12 enterprise risk sectors to load curated benchmark datasets and specialized domain analysis, or upload your own CSV file or public dataset URL below.
            </p>
          </div>
          <button
            type="button"
            id="xr-goto-step2-top-btn"
            class="xr-btn-royal xr-btn-sm"
            ${!hasReadyDataset ? "disabled" : ""}
          >
            <span>Open ${escapeHtml(selectedSec)} Workspace</span>
            <span>→</span>
          </button>
        </div>

        <!-- 12 Sector Cards Grid (Phase 5B Photo Cards) -->
        <div class="xr-sector-explorer-grid xr-sector-photo-grid">
          ${sectorCardsHtml}
        </div>

        <!-- Ingestion Source Switcher -->
        <div class="xr-source-switcher" role="tablist">
          <button
            type="button"
            class="xr-source-tab ${state.sourceMode === "library" ? "xr-source-tab-active" : ""}"
            data-source-mode="library"
          >
            ${NAV_ICONS.library}
            <span>Built-in Benchmark (${escapeHtml(selectedSec)})</span>
          </button>
          <button
            type="button"
            class="xr-source-tab ${state.sourceMode === "upload" ? "xr-source-tab-active" : ""}"
            data-source-mode="upload"
          >
            ${NAV_ICONS.workspace}
            <span>Upload Local CSV</span>
          </button>
          <button
            type="button"
            class="xr-source-tab ${state.sourceMode === "url" ? "xr-source-tab-active" : ""}"
            data-source-mode="url"
          >
            ${NAV_ICONS.insights}
            <span>Import Public CSV URL</span>
          </button>
        </div>

        ${step1SourceHtml}
        ${previewTableHtml}

        <div class="xr-wizard-footer">
          <div style="font-size:0.84rem;color:var(--xr-text-secondary)">
            ✓ Ready: <strong>${escapeHtml(activeDatasetLabel)}</strong>
          </div>
          <button
            type="button"
            id="xr-goto-step2-btn"
            class="xr-btn-royal"
            ${!hasReadyDataset ? "disabled" : ""}
          >
            <span>Next</span>
            <span>→</span>
          </button>
        </div>
      </section>
    `;
  }

  // -------------------------------------------------------------------------
  // STEP 2 CONTENT: ENTER DETAILS (MATCHING SCREEN 3 & 6)
  // Two-Column Form Layout with Sector Badge Illustration
  // -------------------------------------------------------------------------
  if (activeStep === 2) {
    const curSec = state.selectedSectorForUpload || "Healthcare";
    const motto = SECTOR_MOTTOS[curSec] || "AI for a Safer, Smarter Tomorrow.";
    const info = SECTOR_INFO[curSec] || SECTOR_INFO["Other / Custom"];
    const assistant = getActiveAssistant(state);

    const optionsHtml = headers
      .map(
        (col) =>
          `<option value="${escapeHtml(col)}" ${state.targetColumn === col ? "selected" : ""}>${escapeHtml(col)}</option>`
      )
      .join("");

    const schemaMap = {};
    (state.columnSchema || []).forEach((s) => {
      schemaMap[s.name] = s;
    });

    const featureColumns = headers.filter((c) => c !== state.targetColumn);

    const dynamicInputsHtml = featureColumns
      .map((col) => {
        const spec = schemaMap[col] || {
          name: col,
          type: "numerical",
          default_value: "",
        };
        const currentVal =
          state.customInputRecord && state.customInputRecord[col] !== undefined
            ? state.customInputRecord[col]
            : spec.default_value ?? "";

        if (spec.type === "categorical" && Array.isArray(spec.options) && spec.options.length > 0) {
          const opts = spec.options
            .map(
              (opt) =>
                `<option value="${escapeHtml(opt)}" ${String(currentVal) === String(opt) ? "selected" : ""}>${escapeHtml(opt)}</option>`
            )
            .join("");
          return `
            <div class="xr-field">
              <label class="xr-label" for="xr-feat-${escapeHtml(col)}">${escapeHtml(col)}</label>
              <select
                id="xr-feat-${escapeHtml(col)}"
                class="xr-select"
                data-feature-input="${escapeHtml(col)}"
                data-feature-type="categorical"
              >
                ${opts}
              </select>
            </div>
          `;
        }

        return `
          <div class="xr-field">
            <label class="xr-label" for="xr-feat-${escapeHtml(col)}">${escapeHtml(col)}</label>
            <input
              id="xr-feat-${escapeHtml(col)}"
              type="number"
              step="any"
              value="${escapeHtml(currentVal)}"
              class="xr-input"
              data-feature-input="${escapeHtml(col)}"
              data-feature-type="numerical"
            />
          </div>
        `;
      })
      .join("");

    return `
      ${wizardHeaderHtml}
      ${renderAssistantHUD(state)}

      <form id="xr-predict-form">
        <section class="xr-card">
          <div class="xr-card-header">
            <div>
              <h2 class="xr-card-title">
                Enter Details (${escapeHtml(curSec)} — ${escapeHtml(state.selectedLibraryDataset?.name || "Risk Prediction")})
              </h2>
              <p class="xr-card-desc">
                The same framework can be used for different sectors. Input fields are dynamically generated from the active dataset schema.
              </p>
            </div>
            <button type="button" class="xr-btn-secondary xr-btn-sm" data-wizard-step="1">
              ← Change Sector
            </button>
          </div>

          <div class="xr-form-two-column-wrap">
            <div>
              <!-- Two-Column Grid of Dynamic Inputs (Screens 3 & 6) -->
              <div class="xr-form-grid-2col">
                ${dynamicInputsHtml}
              </div>

              <!-- Target, Task Type & Model Selection -->
              ${(() => {
                const effTask = resolveEffectiveTaskType();
                const modelOpts = getModelsForTask(effTask);
                const selectedId = normalizeSelectedModelForTask(effTask);
                const selectedObj = modelOpts.find((m) => m.id === selectedId) || modelOpts[0];
                return `
                  <div class="xr-model-step-grid">
                    <div class="xr-field">
                      <label for="target-column-select" class="xr-label">Target Column <span class="xr-req">*</span></label>
                      <select id="target-column-select" class="xr-select" required>
                        ${optionsHtml}
                      </select>
                    </div>
                    <div class="xr-field">
                      <label for="task-type-select" class="xr-label">Task Type</label>
                      <select id="task-type-select" class="xr-select">
                        <option value="auto" ${state.taskType === "auto" ? "selected" : ""}>Auto-Detect (${effTask === "regression" ? "Regression" : "Classification"})</option>
                        <option value="classification" ${state.taskType === "classification" ? "selected" : ""}>Classification</option>
                        <option value="regression" ${state.taskType === "regression" ? "selected" : ""}>Regression</option>
                      </select>
                    </div>
                    <div class="xr-field">
                      <label for="model-type-select" class="xr-label">ML Model (${effTask === "regression" ? "Regression" : "Classification"})</label>
                      <select id="model-type-select" class="xr-select">
                        ${modelOpts
                          .map(
                            (m) =>
                              `<option value="${escapeHtml(m.id)}" ${selectedId === m.id ? "selected" : ""}>${escapeHtml(m.label)}</option>`
                          )
                          .join("")}
                      </select>
                    </div>
                  </div>
                  <div style="margin-top:0.65rem;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.6rem;font-size:0.78rem;color:#B9A5AB">
                    <span>
                      Active Estimator: <strong style="color:#FFF1F2">${escapeHtml(selectedObj.label)}</strong> · SHAP Engine: <code>${escapeHtml(selectedObj.explainerLabel)}</code>
                    </span>
                    <button type="button" class="xr-btn-secondary xr-btn-sm" id="xr-open-benchmark-step2-btn">
                      Compare All 3 Models →
                    </button>
                  </div>
                `;
              })()}
            </div>

            <!-- Right Side AI Companion Workspace Panel (~35-40% width) -->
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
                      Adjust the input parameters on the left to evaluate this specific profile. ${
                        getModelsForTask(resolveEffectiveTaskType()).find((m) => m.id === state.selectedModelType)?.family === "tree"
                          ? "Your selected tree ensemble evaluates non-linear threshold splits with TreeSHAP and LIME attributions on a leakage-safe holdout split."
                          : "Our regularized linear model calculates exact standardized feature coefficients, SHAP LinearExplainer, and LIME attributions with leakage-safe holdout evaluation."
                      }
                    </div>
                  </div>
                </div>
              </div>
            </aside>
          </div>

          <div class="xr-wizard-footer">
            <button type="button" class="xr-btn-secondary" data-wizard-step="1" ${state.isSubmitting ? "disabled" : ""}>
              ← Back
            </button>
            <button type="submit" class="xr-btn-royal" ${state.isSubmitting ? "disabled" : ""}>
              ${state.isSubmitting ? "Predicting Risk..." : "Predict Risk"}
            </button>
          </div>
        </section>
      </form>

      ${
        state.isSubmitting
          ? `
        <div class="xr-loading-banner">
          <div class="xr-spinner"></div>
          <div>
            <strong>Training Leakage-Free Estimator &amp; Generating Explanations...</strong>
            <div style="font-size:0.82rem;color:var(--xr-text-secondary);margin-top:0.2rem">
              Splitting train/holdout partitions, standardizing features, evaluating holdout metrics, and scoring your input record.
            </div>
          </div>
        </div>
      `
          : ""
      }
    `;
  }

  // -------------------------------------------------------------------------
  // STEP 3 CONTENT: PREDICTION RESULTS (MATCHING SCREENS 4 & 7)
  // Large Icon + Risk Title on Left, Confidence on Right, Probability Breakdown, Callout Box
  // -------------------------------------------------------------------------
  const r = state.result;
  const primary = r?.primary_prediction || null;
  const risk = primary?.risk_assessment || null;
  const isCls = r?.task_type === "classification";
  const riskCategory = (risk?.category || "LOW RISK").toUpperCase();

  // Determine icon and color classes matching Prototype Screens 4 & 7
  let iconClass = "xr-icon-green";
  let titleClass = "xr-text-green";
  let iconSvg = `<svg viewBox="0 0 24 24"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>`;
  let calloutType = "good";
  let narrativeText = "The provided record demonstrates low risk based on the model features.";
  let calloutTitle = "Good News!";
  let calloutMsg = "This profile shows a low risk of negative outcome based on the provided information.";

  if (riskCategory.includes("HIGH")) {
    iconClass = "xr-icon-red";
    titleClass = "xr-text-red";
    iconSvg = `<svg viewBox="0 0 24 24"><polygon points="12 2 22 20 2 20 12 2"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`;
    calloutType = "alert";
    narrativeText = "The provided record demonstrates high risk. Appropriate risk mitigation is advised.";
    calloutTitle = "Attention!";
    calloutMsg = "Based on the provided details, the risk is high. Please review recommended safeguards.";
  } else if (riskCategory.includes("MODERATE")) {
    iconClass = "xr-icon-orange";
    titleClass = "xr-text-orange";
    iconSvg = `<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>`;
    calloutType = "alert";
    narrativeText = "The provided record demonstrates moderate risk. Active monitoring recommended.";
    calloutTitle = "Notice:";
    calloutMsg = "Moderate risk tier detected. Track contributing factors closely.";
  } else if (riskCategory.includes("LOW")) {
    iconClass = "xr-icon-yellow";
    titleClass = "xr-text-yellow";
    iconSvg = `<svg viewBox="0 0 24 24"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><circle cx="12" cy="12" r="3"/></svg>`;
    calloutType = "good";
    narrativeText = "The provided record demonstrates low risk tier.";
    calloutTitle = "Good News!";
    calloutMsg = "This profile exhibits stable indicators with low risk of failure.";
  }

  // Phase 1 & Metric Consistency Remediation: Scientific Integrity & Data Mapping
  // 1. Never use regression R² as individual prediction confidence.
  // 2. Never interchange adverse-class Risk Probability with maximum-class Prediction Certainty.
  // 3. Resolve both metrics independently from actual backend class probabilities and risk metadata.
  const clsMetrics = isCls
    ? resolveClassificationRiskAndCertainty(r, primary)
    : { riskProbPct: null, certaintyPct: null, adverseClass: null, winningClass: null };
  const confidencePct = clsMetrics.certaintyPct;
  const riskProbPct = clsMetrics.riskProbPct;
  const adverseClass = clsMetrics.adverseClass;
  const winningClass = clsMetrics.winningClass;

  const confidenceBarColor = iconClass === "xr-icon-red" ? "#dc2626" : iconClass === "xr-icon-orange" ? "#ea580c" : iconClass === "xr-icon-yellow" ? "#eab308" : "#16a34a";

  // Build dynamic class probability distribution rows (Screen 4 & 7)
  let probBreakdownHtml = "";
  if (isCls && primary?.probabilities && Object.keys(primary.probabilities).length > 0) {
    const entries = Object.entries(primary.probabilities);
    const rowsHtml = entries.map(([clsKey, probVal]) => {
      const pct = Math.max(0, Math.min(100, Number(probVal) * 100));
      const isBenign = isBenignClassLabel(clsKey);
      const isAdverse = adverseClass
        ? String(clsKey) === String(adverseClass)
        : isAdverseClassLabel(clsKey);
      const dotColor = isAdverse ? "#dc2626" : isBenign ? "#16a34a" : "#f59e0b";
      const isWinner = winningClass !== null && String(clsKey) === String(winningClass);
      const classLabel = isAdverse
        ? `Adverse Risk Class (${escapeHtml(clsKey)})${isWinner ? " • Predicted" : ""}`
        : isBenign
        ? `Baseline / Negative Class (${escapeHtml(clsKey)})${isWinner ? " • Predicted" : ""}`
        : `Class ${escapeHtml(clsKey)}${isWinner ? " • Predicted" : ""}`;

      return `
        <div class="xr-prob-row">
          <div class="xr-prob-dot-label">
            <span style="color:${dotColor};font-size:1.1rem">●</span>
            <span>${classLabel}</span>
          </div>
          <div class="xr-prob-pct-val">${pct.toFixed(1)}%</div>
          <div class="xr-prob-bar-track">
            <div class="xr-prob-bar-fill" style="width:${pct}%;background:${dotColor}"></div>
          </div>
        </div>
      `;
    }).join("");

    probBreakdownHtml = `
      <section class="xr-probability-section">
        <div class="xr-probability-title">Dynamic Class Probability Breakdown</div>
        ${rowsHtml}
      </section>
    `;
  }

  // Hero Right Box: Differentiate Classification vs Regression cleanly
  let heroMetricBoxHtml = "";
  if (isCls) {
    if (riskProbPct !== null) {
      const barWidth = Math.max(0, Math.min(100, riskProbPct));
      const gaugeHtml = renderSemiCircularRiskGaugeHtml({
        riskAssessment: risk,
        valueLabel: `${riskProbPct.toFixed(1)}%`,
        subLabel: "Risk Probability",
        fillFraction: barWidth / 100,
        ariaLabel: `Risk assessment gauge: ${risk?.category || "Risk"} at ${riskProbPct.toFixed(1)}%`,
        lightBg: true,
      });
      heroMetricBoxHtml = `
        <div class="xr-confidence-box">
          ${gaugeHtml}
          <span class="xr-confidence-label">Model-Estimated Risk Probability</span>
          <div class="xr-confidence-number" style="color:${confidenceBarColor}">${riskProbPct.toFixed(1)}%</div>
          <div class="xr-confidence-bar-track">
            <div class="xr-confidence-bar-fill" style="width:${barWidth}%;background:${confidenceBarColor}"></div>
          </div>
          <div style="font-size:0.75rem;color:#475569;margin-top:0.4rem;display:flex;flex-direction:column;gap:0.2rem">
            ${adverseClass ? `<span>Adverse risk class: <strong style="color:#0f172a">${escapeHtml(adverseClass)}</strong></span>` : ""}
            ${confidencePct !== null ? `<span>Prediction Certainty: <strong style="color:#0f172a">${confidencePct.toFixed(1)}%</strong>${winningClass ? ` (${escapeHtml(winningClass)})` : ""}</span>` : ""}
          </div>
        </div>
      `;
    } else {
      const barWidth = confidencePct !== null ? Math.max(0, Math.min(100, confidencePct)) : 0;
      const gaugeHtml = renderSemiCircularRiskGaugeHtml({
        riskAssessment: risk,
        valueLabel: confidencePct !== null ? `${confidencePct.toFixed(1)}%` : "N/A",
        subLabel: "Top Class Share",
        fillFraction: confidencePct !== null ? barWidth / 100 : null,
        ariaLabel: `Multiclass risk gauge: ${risk?.category || "Assessed"}`,
        lightBg: true,
      });
      heroMetricBoxHtml = `
        <div class="xr-confidence-box">
          ${gaugeHtml}
          <span class="xr-confidence-label">Prediction Certainty</span>
          <div class="xr-confidence-number" style="color:#0284c7">${confidencePct !== null ? `${confidencePct.toFixed(1)}%` : "N/A"}</div>
          <div class="xr-confidence-bar-track">
            <div class="xr-confidence-bar-fill" style="width:${barWidth}%;background:#0284c7"></div>
          </div>
          <span style="font-size:0.75rem;color:#475569;margin-top:0.35rem;display:block">
            Maximum class probability${winningClass ? ` (${escapeHtml(winningClass)})` : ""}; no single binary adverse class mapped
          </span>
        </div>
      `;
    }
  } else {
    // Regression: NEVER use percentage or confidence. Display exact numerical prediction and holdout evaluation metrics.
    const predValStr = formatExactNumericalPrediction(primary?.predicted_value);
    const isInr = isInrMonetaryUnit(risk?.units, r?.target_column);
    const displayPredStr = isInr
      ? formatLocalizedRegressionOutput(primary?.predicted_value, risk?.units, r?.target_column)
      : `${predValStr}${risk?.units ? ` ${risk.units}` : ""}`;
    const unitStr = risk?.units ? ` ${escapeHtml(risk.units)}` : "";
    const evalParts = [];
    if (r?.metrics?.mae !== undefined && !isNaN(Number(r.metrics.mae))) {
      const maeFormatted = isInr
        ? formatInrCurrency(Number(r.metrics.mae))
        : `${formatIndianNumber(Number(Number(r.metrics.mae).toFixed(2)), { minFractionDigits: 2, maxFractionDigits: 2 })}${unitStr}`;
      evalParts.push(`Holdout MAE: ±${maeFormatted}`);
    }
    if (r?.metrics?.r2 !== undefined && !isNaN(Number(r.metrics.r2))) {
      evalParts.push(`Holdout R²: ${Number(r.metrics.r2).toFixed(4)}`);
    }
    const interval = primary?.prediction_interval;
    if (interval && interval.status === "ok" && interval.lower_bound != null && interval.upper_bound != null) {
      const loTxt = isInr ? formatInrCurrency(interval.lower_bound) : formatExactNumericalPrediction(interval.lower_bound);
      const hiTxt = isInr ? formatInrCurrency(interval.upper_bound) : formatExactNumericalPrediction(interval.upper_bound);
      evalParts.push(`Interval: [${loTxt}, ${hiTxt}]`);
    }
    const evalNote = evalParts.length > 0 ? evalParts.join(" · ") : "Continuous Point Estimate";
    const regGaugeHtml = renderSemiCircularRiskGaugeHtml({
      riskAssessment: risk,
      valueLabel: isInr ? displayPredStr : predValStr,
      subLabel: isInr ? "INR Estimate" : (risk?.units || "Scalar Output"),
      ariaLabel: `Regression risk tier gauge for ${risk?.category || "Scalar Estimate"}`,
      lightBg: true,
    });

    heroMetricBoxHtml = `
      <div class="xr-confidence-box">
        ${regGaugeHtml}
        <span class="xr-confidence-label">Predicted Numerical Output</span>
        <div class="xr-confidence-number" style="color:#0284c7">${escapeHtml(displayPredStr)}</div>
        <span style="font-size:0.75rem;color:#475569;margin-top:0.35rem;display:block">${evalNote}</span>
      </div>
    `;
  }

  return `
    ${wizardHeaderHtml}
    ${renderAssistantHUD(state)}

    <div class="xr-results-stack">
      <!-- Screen 4 & 7: Hero Result Card -->
      <section class="xr-result-hero-proto">
        <div class="xr-result-hero-left">
          <div class="xr-result-icon-large ${iconClass}">
            ${iconSvg}
          </div>
          <div class="xr-result-meta-box">
            <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.4rem">
              <span class="xr-model-pill">Model: ${escapeHtml(formatModelDisplayName(r?.model?.name))}</span>
              <span class="xr-badge">${escapeHtml((r?.model?.family || "linear") === "tree" ? "Tree Ensemble · TreeExplainer" : "Linear Baseline · LinearExplainer")}</span>
            </div>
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
      </section>

      <!-- Risk Probability Breakdown -->
      ${probBreakdownHtml}

      <!-- Callout Status Card (Screen 4 & 7) -->
      <div class="${calloutType === 'good' ? 'xr-callout-status-good' : 'xr-callout-status-alert'}">
        <div class="${calloutType === 'good' ? 'xr-callout-icon-green' : 'xr-callout-icon-red'}">
          ${calloutType === 'good' ? '✓' : '!'}
        </div>
        <div class="xr-callout-text">
          <strong>${calloutTitle}</strong>
          <span>${calloutMsg}</span>
        </div>
      </div>

      <!-- Action Buttons to View Explainability -->
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:1rem;margin-bottom:1.5rem">
        <button type="button" class="xr-btn-secondary" data-wizard-step="1">
          ← Run Another Prediction
        </button>
        <button type="button" class="xr-btn-royal" data-nav-view="explainability">
          <span>Why This Prediction? (View Explainability)</span>
          <span>→</span>
        </button>
      </div>

      <!-- Secondary Evaluation Details & Predictions Table for Reference -->
      ${renderResultsSummaryCard(r)}
      ${renderPredictionsTableCard(r.task_type, r.predictions)}
    </div>
  `;
}


function renderResultsSummaryCard(r) {
  if (!r) return "";
  const {
    task_type,
    target_column,
    dataset_summary,
    dataset_source,
    preprocessing,
    model,
    metrics = {},
  } = r;

  const isCls = task_type === "classification";
  const sector = dataset_source?.sector || "General Risk";
  const modelName = (model?.selected_model || model?.name || "L2 Estimator").replace(/_/g, " ");
  const testRows = dataset_summary?.test_rows ?? 0;
  const isSmallHoldout = testRows > 0 && testRows <= 10;
  const units = r?.primary_prediction?.risk_assessment?.units || "";

  let kpiCardsHtml = "";

  if (isCls) {
    kpiCardsHtml = `
      <div class="xr-eval-kpi-card">
        <div class="xr-eval-kpi-top">
          <span class="xr-eval-kpi-name">Holdout Accuracy</span>
          <span class="xr-badge xr-badge-accent">Macro</span>
        </div>
        <div class="xr-eval-kpi-val accent">
          ${metrics.accuracy !== undefined ? `${(Number(metrics.accuracy) * 100).toFixed(1)}%` : "N/A"}
        </div>
        <div class="xr-bar-track">
          <div class="xr-bar-fill" style="width:${Math.max(0, Math.min(100, (metrics.accuracy || 0) * 100))}%"></div>
        </div>
        <p class="xr-eval-kpi-desc">
          Fraction of held-out test instances correctly classified across all target categories.
        </p>
      </div>

      <div class="xr-eval-kpi-card">
        <div class="xr-eval-kpi-top">
          <span class="xr-eval-kpi-name">Macro Precision</span>
          <span class="xr-badge">PPV</span>
        </div>
        <div class="xr-eval-kpi-val cyan">
          ${metrics.precision_macro !== undefined ? `${(Number(metrics.precision_macro) * 100).toFixed(1)}%` : "N/A"}
        </div>
        <div class="xr-bar-track">
          <div class="xr-bar-fill" style="width:${Math.max(0, Math.min(100, (metrics.precision_macro || 0) * 100))}%;background:#22D3EE"></div>
        </div>
        <p class="xr-eval-kpi-desc">
          Unweighted mean positive predictive value: ability of the model not to mislabel negative samples as positive.
        </p>
      </div>

      <div class="xr-eval-kpi-card">
        <div class="xr-eval-kpi-top">
          <span class="xr-eval-kpi-name">Macro Recall</span>
          <span class="xr-badge">Sensitivity</span>
        </div>
        <div class="xr-eval-kpi-val gold">
          ${metrics.recall_macro !== undefined ? `${(Number(metrics.recall_macro) * 100).toFixed(1)}%` : "N/A"}
        </div>
        <div class="xr-bar-track">
          <div class="xr-bar-fill" style="width:${Math.max(0, Math.min(100, (metrics.recall_macro || 0) * 100))}%;background:#F59E0B"></div>
        </div>
        <p class="xr-eval-kpi-desc">
          Unweighted mean sensitivity: fraction of actual positive events successfully captured by the model.
        </p>
      </div>

      <div class="xr-eval-kpi-card">
        <div class="xr-eval-kpi-top">
          <span class="xr-eval-kpi-name">Macro F1 Score</span>
          <span class="xr-badge">Harmonic</span>
        </div>
        <div class="xr-eval-kpi-val emerald">
          ${metrics.f1_macro !== undefined ? `${(Number(metrics.f1_macro) * 100).toFixed(1)}%` : "N/A"}
        </div>
        <div class="xr-bar-track">
          <div class="xr-bar-fill" style="width:${Math.max(0, Math.min(100, (metrics.f1_macro || 0) * 100))}%;background:#10B981"></div>
        </div>
        <p class="xr-eval-kpi-desc">
          Harmonic mean of precision and recall balancing false alarms against missed risks.
        </p>
      </div>

      <div class="xr-eval-kpi-card">
        <div class="xr-eval-kpi-top">
          <span class="xr-eval-kpi-name">Binary ROC-AUC</span>
          <span class="xr-badge">Rank-Sum</span>
        </div>
        <div class="xr-eval-kpi-val accent">
          ${metrics.roc_auc !== undefined ? Number(metrics.roc_auc).toFixed(4) : "N/A"}
        </div>
        <div class="xr-bar-track">
          <div class="xr-bar-fill" style="width:${Math.max(0, Math.min(100, (metrics.roc_auc || 0) * 100))}%"></div>
        </div>
        <p class="xr-eval-kpi-desc">
          Area Under Receiver Operating Characteristic: probability that a randomly chosen positive outranks a negative.
        </p>
      </div>

      <div class="xr-eval-kpi-card">
        <div class="xr-eval-kpi-top">
          <span class="xr-eval-kpi-name">Brier / Calibration Error</span>
          <span class="xr-badge">Probability</span>
        </div>
        <div class="xr-eval-kpi-val cyan">
          ${metrics.brier_score !== undefined ? Number(metrics.brier_score).toFixed(4) : "N/A"}
        </div>
        <p class="xr-eval-kpi-desc">
          Brier score (0.00 ideal).${metrics.ece != null ? ` ECE: <strong>${Number(metrics.ece).toFixed(4)}</strong>` : ""}${metrics.mce != null ? ` · MCE: <strong>${Number(metrics.mce).toFixed(4)}</strong>` : ""}${metrics.pr_auc != null ? ` · PR-AUC: <strong>${Number(metrics.pr_auc).toFixed(4)}</strong>` : ""}
        </p>
      </div>
    `;
  } else {
    const conf = r?.evaluation_details?.conformal_uncertainty;
    const isConfOk = conf && conf.status === "ok" && conf.interval_half_width != null;
    kpiCardsHtml = `
      <div class="xr-eval-kpi-card">
        <div class="xr-eval-kpi-top">
          <span class="xr-eval-kpi-name">Mean Absolute Error (MAE)</span>
          <span class="xr-badge">Linear</span>
        </div>
        <div class="xr-eval-kpi-val accent">
          ${metrics.mae !== undefined ? `±${Number(metrics.mae).toFixed(2)}` : "N/A"} ${escapeHtml(units)}
        </div>
        <p class="xr-eval-kpi-desc">
          Average magnitude of prediction errors in original target units without considering direction: (1/n) Σ|y - ŷ|.
        </p>
      </div>

      <div class="xr-eval-kpi-card">
        <div class="xr-eval-kpi-top">
          <span class="xr-eval-kpi-name">Root Mean Squared Error (RMSE)</span>
          <span class="xr-badge">Variance</span>
        </div>
        <div class="xr-eval-kpi-val gold">
          ${metrics.rmse !== undefined ? `${Number(metrics.rmse).toFixed(2)}` : "N/A"} ${escapeHtml(units)}
        </div>
        <p class="xr-eval-kpi-desc">
          Square root of average squared residual errors; penalizes large outlier errors more severely than MAE.
        </p>
      </div>

      <div class="xr-eval-kpi-card">
        <div class="xr-eval-kpi-top">
          <span class="xr-eval-kpi-name">Mean Squared Error (MSE)</span>
          <span class="xr-badge">Loss</span>
        </div>
        <div class="xr-eval-kpi-val cyan">
          ${metrics.mse !== undefined ? Number(metrics.mse).toFixed(2) : "N/A"}
        </div>
        <p class="xr-eval-kpi-desc">
          Expected squared deviation on holdout split: (1/n) Σ(y - ŷ)². Core optimization loss metric for Ridge regression.
        </p>
      </div>

      <div class="xr-eval-kpi-card">
        <div class="xr-eval-kpi-top">
          <span class="xr-eval-kpi-name">Holdout R² Variance</span>
          <span class="xr-badge">Goodness-of-Fit</span>
        </div>
        <div class="xr-eval-kpi-val emerald">
          ${metrics.r2 !== undefined ? Number(metrics.r2).toFixed(4) : "N/A"}
        </div>
        <p class="xr-eval-kpi-desc">
          Coefficient of determination: fraction of total holdout target variance explained by the model (1.00 is ideal).
        </p>
      </div>

      <div class="xr-eval-kpi-card">
        <div class="xr-eval-kpi-top">
          <span class="xr-eval-kpi-name">Explained Variance Score</span>
          <span class="xr-badge">Unbiased</span>
        </div>
        <div class="xr-eval-kpi-val accent">
          ${metrics.explained_variance !== undefined
            ? Number(metrics.explained_variance).toFixed(4)
            : (metrics.r2 !== undefined ? Number(metrics.r2).toFixed(4) : "N/A")}
        </div>
        <p class="xr-eval-kpi-desc">
          Fraction of target variance accounted for by the predictor, independent of systematic constant mean residual bias.
        </p>
      </div>
      ${
        isConfOk
          ? `
      <div class="xr-eval-kpi-card">
        <div class="xr-eval-kpi-top">
          <span class="xr-eval-kpi-name">Split-Conformal 90% Radius</span>
          <span class="xr-badge">Uncertainty</span>
        </div>
        <div class="xr-eval-kpi-val gold">
          ±${formatIndianNumber(Number(Number(conf.interval_half_width).toFixed(2)), { minFractionDigits: 2, maxFractionDigits: 2 })} ${escapeHtml(units)}
        </div>
        <p class="xr-eval-kpi-desc">
          Leakage-free empirical residual quantile (${conf.empirical_holdout_coverage != null ? `Holdout coverage: ${(Number(conf.empirical_holdout_coverage) * 100).toFixed(1)}%` : "calibrated uncertainty band"}).
        </p>
      </div>
      `
          : ""
      }
    `;
  }

  return `
    <section class="xr-card" style="border-top:3px solid #E11D48">
      <div class="xr-card-header">
        <div>
          <div style="display:flex;align-items:center;gap:0.55rem;flex-wrap:wrap;margin-bottom:0.4rem">
            <span class="xr-sector-tag">${escapeHtml(sector)}</span>
            <span class="xr-badge xr-badge-accent">Task: ${escapeHtml(String(task_type).toUpperCase())}</span>
            <span class="xr-badge">Target: <code>${escapeHtml(target_column)}</code></span>
          </div>
          <h2 class="xr-card-title" style="font-size:1.25rem;color:#FFF1F2">
            Screen 6 — Model Evaluation &amp; Holdout Reliability Diagnostics
          </h2>
          <p class="xr-card-desc">
            Rigorous out-of-sample evaluation on <strong>${testRows} unseen holdout records</strong> with strict train-only preprocessing isolation.
          </p>
        </div>
      </div>

      <div class="xr-eval-meta-grid">
        <div class="xr-eval-stat-box">
          <span class="xr-eval-stat-label">Trained Estimator</span>
          <strong class="xr-eval-stat-val">${escapeHtml(modelName)}</strong>
          <span class="xr-eval-stat-sub">
            ${isCls ? `Classes: ${escapeHtml((model?.classes || []).join(", "))}` : `Continuous output estimator (${escapeHtml(units || "scalar")})`}
          </span>
        </div>

        <div class="xr-eval-stat-box">
          <span class="xr-eval-stat-label">Train / Holdout Partition</span>
          <strong class="xr-eval-stat-val">${dataset_summary?.total_valid_rows ?? "N/A"} Total Rows</strong>
          <span class="xr-eval-stat-sub">
            Train fit: ${dataset_summary?.train_rows} rows | Holdout test: ${testRows} rows (20%)
          </span>
          ${isSmallHoldout ? `<span class="xr-eval-sample-badge">⚠ Small Holdout Split (N=${testRows})</span>` : ""}
        </div>

        <div class="xr-eval-stat-box">
          <span class="xr-eval-stat-label">Leakage Safeguard</span>
          <strong class="xr-eval-stat-val" style="color:#10B981">
            ${preprocessing?.fitted_on === "train_split_only" ? "Verified (Train-Only Fit)" : "Partition Isolated"}
          </strong>
          <span class="xr-eval-stat-sub">
            Imputation medians &amp; scalers fitted exclusively on training rows.
          </span>
        </div>

        <div class="xr-eval-stat-box">
          <span class="xr-eval-stat-label">Empirical Scope</span>
          <strong class="xr-eval-stat-val">Out-of-Sample Verification</strong>
          <span class="xr-eval-stat-sub">
            Assesses generalization fit; does not guarantee future accuracy under concept drift.
          </span>
        </div>
      </div>
    </section>

    <section class="xr-card">
      <div class="xr-card-header">
        <div>
          <h3 class="xr-card-title" style="font-size:1.05rem">
            ${isCls ? "Classification Performance Metrics (Unseen Holdout Data)" : "Regression Performance Metrics (Unseen Holdout Data)"}
          </h3>
          <p class="xr-card-desc">
            ${isCls
              ? "Standardized evaluation metrics quantifying decision boundary precision, sensitivity, discriminative power, and calibration."
              : "Residual error metrics measuring absolute deviation, variance penalties, and goodness-of-fit against holdout ground truth."}
          </p>
        </div>
      </div>

      <div class="xr-eval-kpi-grid">
        ${kpiCardsHtml}
      </div>
    </section>
  `;
}

function renderRiskDistributionCard(r) {
  if (!r) return "";
  const dist = r.evaluation_details?.risk_distribution || r.risk_distribution;
  if (!dist || typeof dist !== "object") return "";

  const getCount = (spacedKey, slugKey) => {
    return Number(dist[spacedKey] ?? dist[slugKey] ?? 0);
  };

  const totalMapped = RISK_TIER_SPECS.reduce((acc, t) => acc + getCount(t.spacedKey, t.slugKey), 0);
  const unmappedCount = getCount("UNMAPPED", "UNMAPPED");
  const total = Math.max(1, totalMapped + unmappedCount);

  if (totalMapped === 0) {
    return `
      <section class="xr-card">
        <div class="xr-card-header">
          <div>
            <h3 class="xr-card-title">Holdout Semantic Risk Category Distribution</h3>
            <p class="xr-card-desc">
              No mapped 4-level risk categories were returned for this unmapped target variable. Raw scalar predictions are preserved without fabricated tiers.
            </p>
          </div>
        </div>
      </section>
    `;
  }

  const stackedBarHtml = renderStackedRiskDistributionBarHtml(dist);

  return `
    <section class="xr-card">
      <div class="xr-card-header">
        <div>
          <h3 class="xr-card-title">Holdout Semantic Risk Category Distribution</h3>
          <p class="xr-card-desc">
            Distribution of unseen test instances categorized across XRisk's verified 4-tier domain risk thresholds (Green, Yellow, Orange, Red).
          </p>
        </div>
      </div>
      ${stackedBarHtml}
      <div class="xr-metrics-grid">
        ${RISK_TIER_SPECS
          .map((t) => {
            const count = getCount(t.spacedKey, t.slugKey);
            const pct = ((count / total) * 100).toFixed(1);
            return `
              <div class="xr-metric-card">
                <div class="xr-metric-top">
                  <span class="xr-risk-pill ${t.pillClass}"><span>${t.icon}</span> <span>${escapeHtml(t.label)}</span></span>
                  <strong class="xr-metric-num" style="color:${t.brightHex}">${count}</strong>
                </div>
                <div class="xr-bar-track" role="progressbar" aria-valuenow="${Math.round(Number(pct))}" aria-valuemin="0" aria-valuemax="100" aria-label="${escapeHtml(t.label)} holdout share">
                  <div class="xr-bar-fill" style="width:${pct}%;background:${t.hex}"></div>
                </div>
                <p class="xr-metric-desc">${pct}% of holdout evaluation records (${count} of ${totalMapped})</p>
              </div>
            `;
          })
          .join("")}
      </div>
    </section>
  `;
}

function renderClassificationCurvesCard(r) {
  if (!r || r.task_type !== "classification" || !r.evaluation_details) return "";
  const details = r.evaluation_details;
  const rocCurve = details.roc_curve || [];
  const prCurve = details.pr_curve || [];
  const calBins = details.calibration_bins || [];

  if (rocCurve.length === 0 && prCurve.length === 0 && calBins.length === 0) {
    return `
      <section class="xr-card">
        <div class="xr-empty-state">
          <h3>Classification Curves Unavailable</h3>
          <p>
            ROC, Precision–Recall, and calibration trajectories could not be generated for this target split (for example, multiclass targets or insufficient calibration samples).
          </p>
        </div>
      </section>
    `;
  }

  const rocGeom = buildClassificationCurveGeometry({ type: "roc", points: rocCurve });
  const { chartW, chartH, padL, padT, plotW, plotH } = rocGeom;

  const renderUnavailableCurveBox = (title, msg) => `
    <div class="xr-eval-chart-card">
      <div class="xr-eval-chart-header">
        <div>
          <h4 class="xr-eval-chart-title">${escapeHtml(title)}</h4>
          <p class="xr-eval-chart-sub">Unavailable for current target configuration</p>
        </div>
        <span class="xr-badge xr-badge-muted">Unavailable</span>
      </div>
      <div class="xr-eval-svg-wrap" style="padding:2.2rem 1rem;text-align:center;color:#B9A5AB;font-size:0.8rem">
        ${escapeHtml(msg)}
      </div>
    </div>
  `;

  const axisGridTicksHtml = `
    ${[0.25, 0.5, 0.75].map((g) => `
      <line x1="${padL + g * plotW}" y1="${padT}" x2="${padL + g * plotW}" y2="${padT + plotH}" stroke="rgba(72,35,47,0.5)" stroke-dasharray="3 3" />
      <line x1="${padL}" y1="${padT + (1 - g) * plotH}" x2="${padL + plotW}" y2="${padT + (1 - g) * plotH}" stroke="rgba(72,35,47,0.5)" stroke-dasharray="3 3" />
      <text x="${(padL + g * plotW).toFixed(1)}" y="${padT + plotH + 13}" text-anchor="middle" font-size="8.5" fill="#B9A5AB">${g.toFixed(2)}</text>
      <text x="${padL - 5}" y="${(padT + (1 - g) * plotH + 3).toFixed(1)}" text-anchor="end" font-size="8.5" fill="#B9A5AB">${g.toFixed(2)}</text>
    `).join("")}
    <text x="${padL}" y="${padT + plotH + 13}" font-size="8.5" fill="#B9A5AB">0.0</text>
    <text x="${padL + plotW}" y="${padT + plotH + 13}" text-anchor="end" font-size="8.5" fill="#B9A5AB">1.0</text>
    <text x="${padL - 5}" y="${padT + 8}" text-anchor="end" font-size="8.5" fill="#B9A5AB">1.0</text>
    <text x="${padL - 5}" y="${padT + plotH}" text-anchor="end" font-size="8.5" fill="#B9A5AB">0.0</text>
  `;

  const rocCardHtml = rocCurve.length === 0
    ? renderUnavailableCurveBox("ROC Curve", "Binary ROC curve is omitted when evaluating multiclass targets or single-class holdout splits.")
    : `
      <div class="xr-eval-chart-card">
        <div class="xr-eval-chart-header">
          <div>
            <h4 class="xr-eval-chart-title">ROC Curve</h4>
            <p class="xr-eval-chart-sub">
              ROC-AUC = ${r.metrics?.roc_auc !== undefined ? Number(r.metrics.roc_auc).toFixed(4) : "N/A"}
            </p>
          </div>
          <span class="xr-badge xr-badge-accent">Target: ${escapeHtml(details.positive_class || "Adverse")}</span>
        </div>

        <div class="xr-eval-svg-wrap">
          <svg class="xr-eval-svg" viewBox="0 0 ${chartW} ${chartH}" role="img" aria-label="ROC Curve">
            <title>ROC Curve (AUC: ${r.metrics?.roc_auc !== undefined ? Number(r.metrics.roc_auc).toFixed(4) : "N/A"})</title>
            <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#100A0D" stroke="#48232F" stroke-width="1" />
            ${axisGridTicksHtml}
            <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT}" stroke="rgba(255,241,242,0.32)" stroke-dasharray="4 4" stroke-width="1.2" />
            ${rocGeom.areaPoints ? `<polygon points="${rocGeom.areaPoints}" fill="rgba(251,113,133,0.14)" />` : ""}
            <polyline fill="none" stroke="#FB7185" stroke-width="2.8" points="${rocGeom.polyPoints}" style="filter:drop-shadow(0 0 6px rgba(251,113,133,0.5))" />
            ${rocGeom.coords.map(({ pt, cx, cy }) => `
              <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.5" fill="#FB7185" stroke="#100A0D" stroke-width="1.5">
                <title>Threshold: ${pt.threshold} | TPR (Sensitivity): ${(pt.tpr * 100).toFixed(1)}% | FPR: ${(pt.fpr * 100).toFixed(1)}%</title>
              </circle>
            `).join("")}
            <text x="${padL + plotW / 2}" y="${chartH - 7}" text-anchor="middle" font-size="10" fill="#B9A5AB">False Positive Rate (FPR)</text>
            <text x="13" y="${padT + plotH / 2}" text-anchor="middle" font-size="10" fill="#B9A5AB" transform="rotate(-90 13 ${padT + plotH / 2})">True Positive Rate (TPR)</text>
          </svg>
        </div>

        <div class="xr-eval-chart-footer">
          <span class="xr-eval-legend-item">
            <span class="xr-eval-legend-line" style="background:#FB7185"></span>
            Empirical ROC
          </span>
          <span class="xr-eval-legend-item">
            <span class="xr-eval-legend-line" style="background:rgba(255,241,242,0.4)"></span>
            Random Baseline (0.5)
          </span>
        </div>
      </div>
    `;

  const prGeom = buildClassificationCurveGeometry({ type: "pr", points: prCurve });
  const prCardHtml = prCurve.length === 0
    ? renderUnavailableCurveBox("Precision–Recall Curve", "Binary Precision–Recall trajectory requires two classes present in the holdout partition.")
    : `
      <div class="xr-eval-chart-card">
        <div class="xr-eval-chart-header">
          <div>
            <h4 class="xr-eval-chart-title">Precision–Recall Curve</h4>
            <p class="xr-eval-chart-sub">${r.metrics?.pr_auc != null ? `PR-AUC = ${Number(r.metrics.pr_auc).toFixed(4)} · ` : ""}Sensitivity vs. PPV</p>
          </div>
          <span class="xr-badge xr-badge-secondary">Target: ${escapeHtml(details.positive_class || "Adverse")}</span>
        </div>

        <div class="xr-eval-svg-wrap">
          <svg class="xr-eval-svg" viewBox="0 0 ${chartW} ${chartH}" role="img" aria-label="Precision Recall Curve">
            <title>Precision–Recall Curve</title>
            <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#100A0D" stroke="#48232F" stroke-width="1" />
            ${axisGridTicksHtml}
            ${prGeom.areaPoints ? `<polygon points="${prGeom.areaPoints}" fill="rgba(34,211,238,0.14)" />` : ""}
            <polyline fill="none" stroke="#22D3EE" stroke-width="2.8" points="${prGeom.polyPoints}" style="filter:drop-shadow(0 0 6px rgba(34,211,238,0.5))" />
            ${prGeom.coords.map(({ pt, cx, cy }) => `
              <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.5" fill="#22D3EE" stroke="#100A0D" stroke-width="1.5">
                <title>Threshold: ${pt.threshold} | Recall: ${(pt.recall * 100).toFixed(1)}% | Precision: ${(pt.precision * 100).toFixed(1)}%</title>
              </circle>
            `).join("")}
            <text x="${padL + plotW / 2}" y="${chartH - 7}" text-anchor="middle" font-size="10" fill="#B9A5AB">Recall (Sensitivity)</text>
            <text x="13" y="${padT + plotH / 2}" text-anchor="middle" font-size="10" fill="#B9A5AB" transform="rotate(-90 13 ${padT + plotH / 2})">Precision (PPV)</text>
          </svg>
        </div>

        <div class="xr-eval-chart-footer">
          <span class="xr-eval-legend-item">
            <span class="xr-eval-legend-line" style="background:#22D3EE"></span>
            PR Trajectory
          </span>
          <span style="font-size:0.7rem;color:#B9A5AB">Evaluates adverse class discovery</span>
        </div>
      </div>
    `;

  const calGeom = buildClassificationCurveGeometry({ type: "calibration", points: calBins });
  const calSubParts = [
    `Brier = ${r.metrics?.brier_score !== undefined ? Number(r.metrics.brier_score).toFixed(4) : "N/A"}`,
  ];
  if (r.metrics?.ece != null) calSubParts.push(`ECE = ${Number(r.metrics.ece).toFixed(4)}`);
  if (r.metrics?.mce != null) calSubParts.push(`MCE = ${Number(r.metrics.mce).toFixed(4)}`);

  const calCardHtml = calBins.length === 0
    ? renderUnavailableCurveBox("Probability Calibration", "Reliability calibration bins were not generated for this holdout split.")
    : `
      <div class="xr-eval-chart-card">
        <div class="xr-eval-chart-header">
          <div>
            <h4 class="xr-eval-chart-title">Probability Calibration</h4>
            <p class="xr-eval-chart-sub">${calSubParts.join(" · ")}</p>
          </div>
          <span class="xr-badge xr-badge-muted">Target: ${escapeHtml(details.positive_class || "Adverse")}</span>
        </div>

        <div class="xr-eval-svg-wrap">
          <svg class="xr-eval-svg" viewBox="0 0 ${chartW} ${chartH}" role="img" aria-label="Probability Calibration Diagram">
            <title>Probability Calibration Diagram (${calSubParts.join(", ")})</title>
            <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#100A0D" stroke="#48232F" stroke-width="1" />
            ${axisGridTicksHtml}
            ${calGeom.coords.map(({ cx, binHeight, pt }) => `
              <rect x="${(cx - 7).toFixed(1)}" y="${(padT + plotH - binHeight).toFixed(1)}" width="14" height="${binHeight.toFixed(1)}" rx="2" fill="rgba(167,139,250,0.22)" stroke="rgba(167,139,250,0.4)">
                <title>Bin ${escapeHtml(pt.bin_range)}: ${pt.count} samples</title>
              </rect>
            `).join("")}
            <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT}" stroke="rgba(255,241,242,0.32)" stroke-dasharray="4 4" stroke-width="1.2" />
            <polyline fill="none" stroke="#A78BFA" stroke-width="2.8" points="${calGeom.polyPoints}" style="filter:drop-shadow(0 0 6px rgba(167,139,250,0.5))" />
            ${calGeom.coords.map(({ pt, cx, cy }) => {
              const pred = Number(pt.mean_predicted_prob ?? 0);
              const obs = Number(pt.observed_positive_rate ?? 0);
              return `
                <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.8" fill="#A78BFA" stroke="#100A0D" stroke-width="1.5">
                  <title>Bin: ${escapeHtml(pt.bin_range)} | N = ${pt.count} rows | Mean Pred: ${(pred * 100).toFixed(1)}% | Observed Rate: ${(obs * 100).toFixed(1)}%</title>
                </circle>
              `;
            }).join("")}
            <text x="${padL + plotW / 2}" y="${chartH - 7}" text-anchor="middle" font-size="10" fill="#B9A5AB">Mean Predicted Probability</text>
            <text x="13" y="${padT + plotH / 2}" text-anchor="middle" font-size="10" fill="#B9A5AB" transform="rotate(-90 13 ${padT + plotH / 2})">Observed Positive Rate</text>
          </svg>
        </div>

        <div class="xr-eval-chart-footer">
          <span class="xr-eval-legend-item">
            <span class="xr-eval-legend-line" style="background:#A78BFA"></span>
            Calibration &amp; Bin Density
          </span>
          <span class="xr-eval-legend-item">
            <span class="xr-eval-legend-line" style="background:rgba(255,241,242,0.4)"></span>
            Ideal (y = x)
          </span>
        </div>
      </div>
    `;

  return `
    <section class="xr-card">
      <div class="xr-card-header">
        <div>
          <h3 class="xr-card-title">Holdout ROC Curve, Precision–Recall Curve &amp; Calibration</h3>
          <p class="xr-card-desc">
            Interactive holdout diagnostic curves generated for adverse risk target class <code style="color:#FB7185;font-weight:700">${escapeHtml(
              details.positive_class || "adverse"
            )}</code>.
          </p>
        </div>
      </div>
      <div class="xr-eval-charts-grid-3">
        ${rocCardHtml}
        ${prCardHtml}
        ${calCardHtml}
      </div>
    </section>
  `;
}

function renderConfusionOrResidualCard(r) {
  if (!r || !r.evaluation_details) return "";
  const details = r.evaluation_details;

  if (r.task_type === "classification" && details.confusion_matrix) {
    const { labels = [], matrix = [] } = details.confusion_matrix;
    const perClass = details.per_class_metrics || [];
    const heatmapRows = buildConfusionHeatmapData(labels, matrix);

    const matrixRowsHtml = heatmapRows.map((hRow) => {
      const cellsHtml = hRow.cells.map((cell) => {
        const cellClass = cell.isDiag ? "xr-cm-diag" : cell.count > 0 ? "xr-cm-off" : "";
        return `
          <td class="${cellClass}" style="background:${cell.bgStyle}" title="Actual: ${escapeHtml(hRow.actualLabel)} | Predicted: ${escapeHtml(cell.predLabel)} | Count: ${cell.count} rows (${cell.rowPct}%)">
            <div>${cell.count}</div>
            <div class="xr-cm-cell-pct">${cell.rowPct}%</div>
          </td>
        `;
      }).join("");

      return `
        <tr>
          <th style="text-align:left;background:#180F14">Actual: <code>${escapeHtml(hRow.actualLabel)}</code></th>
          ${cellsHtml}
        </tr>
      `;
    }).join("");

    const perClassRowsHtml = perClass.map((c) => `
      <tr>
        <td><code>${escapeHtml(c.class_label)}</code></td>
        <td>${(Number(c.precision) * 100).toFixed(1)}%</td>
        <td>${(Number(c.recall) * 100).toFixed(1)}%</td>
        <td><strong style="color:#FFF1F2">${(Number(c.f1) * 100).toFixed(1)}%</strong></td>
        <td><span class="xr-chip">${c.support} rows</span></td>
      </tr>
    `).join("");

    return `
      <section class="xr-card">
        <div class="xr-card-header">
          <div>
            <h3 class="xr-card-title">Confusion Matrix &amp; Per-Class Reliability Breakdown</h3>
            <p class="xr-card-desc">
              Rows represent ground-truth holdout classes; columns represent model predictions. Diagonal cells (Emerald) indicate correct decisions.
            </p>
          </div>
        </div>

        <div class="xr-eval-charts-grid">
          <div>
            <h4 class="xr-sub-heading">Holdout Confusion Matrix (Actual vs. Predicted)</h4>
            <div class="xr-table-wrap">
              <table class="xr-cm-table" aria-label="Confusion Matrix">
                <thead>
                  <tr>
                    <th>Actual \ Predicted</th>
                    ${labels.map((lbl) => `<th>Pred: <code>${escapeHtml(lbl)}</code></th>`).join("")}
                  </tr>
                </thead>
                <tbody>
                  ${matrixRowsHtml}
                </tbody>
              </table>
            </div>
          </div>

          <div>
            <h4 class="xr-sub-heading">Per-Class Holdout Precision, Recall &amp; F1</h4>
            <div class="xr-table-wrap">
              <table class="xr-table xr-table-compact">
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
                  ${perClassRowsHtml}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </section>
    `;
  }

  if (r.task_type === "regression" && details.residual_summary) {
    const rs = details.residual_summary;
    const scatter = details.scatter_points || [];
    const resHist = (details.residual_histogram || []).map((b) => ({
      ...b,
      rangeLabel: b.range || `${b.bin_start} to ${b.bin_end}`,
    }));
    const units = r?.primary_prediction?.risk_assessment?.units || "Units";

    const scatterPairHtml = renderRegressionScatterPairHtml(scatter, {
      units,
      r2: r.metrics?.r2,
      meanResidual: rs.mean_residual,
    });
    const histSvgHtml = renderResidualHistogramSvgHtml(resHist, {
      meanResidual: rs.mean_residual,
    });

    return `
      <section class="xr-card" aria-label="Actual vs Predicted Scatter and Residual Diagnostics">
        <div class="xr-card-header">
          <div>
            <h3 class="xr-card-title">Holdout Regression Diagnostics — Parity, Residuals &amp; Histogram</h3>
            <p class="xr-card-desc">
              Alignment between actual ground truth and point regression estimates across held-out test records.
            </p>
          </div>
        </div>

        <div class="xr-eval-charts-grid">
          ${scatterPairHtml}
        </div>

        <div class="xr-eval-chart-card" style="margin-top:1.25rem">
          <div class="xr-eval-chart-header">
            <div>
              <h4 class="xr-eval-chart-title">Residual Distribution Histogram</h4>
              <p class="xr-eval-chart-sub">
                Error spread: e = Actual − Predicted (${scatter.length} holdout instances)
              </p>
            </div>
            <span class="xr-badge">Error Distribution</span>
          </div>

          <div style="display:grid;grid-template-columns:repeat(auto-fit, minmax(120px, 1fr));gap:0.5rem;margin-bottom:0.5rem">
            <div style="background:#160C12;border:1px solid #48232F;border-radius:6px;padding:0.45rem;text-align:center">
              <span style="font-size:0.68rem;color:#B9A5AB;display:block">Mean Bias</span>
              <strong style="font-size:0.86rem;color:#FFF1F2">${rs.mean_residual}</strong>
            </div>
            <div style="background:#160C12;border:1px solid #48232F;border-radius:6px;padding:0.45rem;text-align:center">
              <span style="font-size:0.68rem;color:#B9A5AB;display:block">Min Residual</span>
              <strong style="font-size:0.86rem;color:#22D3EE">${rs.min_residual}</strong>
            </div>
            <div style="background:#160C12;border:1px solid #48232F;border-radius:6px;padding:0.45rem;text-align:center">
              <span style="font-size:0.68rem;color:#B9A5AB;display:block">Max Residual</span>
              <strong style="font-size:0.86rem;color:#FB7185">${rs.max_residual}</strong>
            </div>
            <div style="background:#160C12;border:1px solid #48232F;border-radius:6px;padding:0.45rem;text-align:center">
              <span style="font-size:0.68rem;color:#B9A5AB;display:block">Max Abs Error</span>
              <strong style="font-size:0.86rem;color:#F59E0B">${rs.max_abs_error}</strong>
            </div>
          </div>

          ${histSvgHtml}

          <div class="xr-eval-chart-footer">
            <span style="font-size:0.72rem;color:#B9A5AB">
              Negative residuals = Over-predicted | Positive residuals = Under-predicted
            </span>
          </div>
        </div>
      </section>
    `;
  }

  return "";
}


function renderDatasetExplorationCard(r) {
  const eda = r?.dataset_exploration;
  if (!eda) return "";

  const numDist = eda.numerical_distributions || [];
  const catDist = eda.categorical_distributions || [];
  const corr = eda.correlation || { features: [], matrix: [] };

  const numCardsHtml = numDist
    .slice(0, 8)
    .map((d) => {
      const bins = d.histogram || [];
      const maxBin = Math.max(1, ...bins.map((b) => b.count || 0));
      const bars = bins
        .map((b) => {
          const hPct = Math.max(6, Math.round(((b.count || 0) / maxBin) * 100));
          return `
            <div class="xr-hist-bar-col" title="${escapeHtml(b.label)}: ${b.count} rows">
              <div class="xr-hist-bar-fill" style="height:${hPct}%"></div>
            </div>
          `;
        })
        .join("");

      return `
        <div class="xr-metric-card">
          <div class="xr-metric-top">
            <strong class="xr-feature-name">${escapeHtml(d.feature)}</strong>
            <span class="xr-feature-type-tag xr-feature-type-num">Mean: ${d.mean}</span>
          </div>
          <div class="xr-hist-mini" aria-label="5-bin histogram for ${escapeHtml(
            d.feature
          )}">${bars}</div>
          <div style="font-size:0.73rem;color:var(--xr-text-secondary);display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.25rem">
            <span>Min: <code>${d.min}</code></span>
            <span>Q1: <code>${d.q1}</code></span>
            <span>Med: <code>${d.median}</code></span>
            <span>Q3: <code>${d.q3}</code></span>
            <span>Max: <code>${d.max}</code></span>
          </div>
        </div>
      `;
    })
    .join("");

  const catCardsHtml = catDist
    .slice(0, 6)
    .map((c) => {
      const freqs = (c.frequencies || [])
        .slice(0, 4)
        .map(
          (f) =>
            `<span class="xr-chip">${escapeHtml(f.category)}: <strong>${
              f.count
            }</strong> (${f.pct}%)</span>`
        )
        .join("");
      return `
        <div class="xr-metric-card">
          <div class="xr-metric-top">
            <strong class="xr-feature-name">${escapeHtml(c.feature)}</strong>
            <span class="xr-feature-type-tag xr-feature-type-cat">${
              c.unique_count
            } Categories</span>
          </div>
          <div class="xr-prob-chips" style="margin-top:0.45rem">${freqs}</div>
          <p class="xr-metric-desc">Missing values: ${c.missing_count}</p>
        </div>
      `;
    })
    .join("");

  const corrHtml =
    corr.features && corr.features.length >= 2
      ? `
      <div style="margin-top:1.25rem">
        <h3 class="xr-sub-heading">Pairwise Pearson Correlation Heatmap (Numerical Features)</h3>
        <div class="xr-table-wrap">
          <table class="xr-table xr-table-compact">
            <thead>
              <tr>
                <th>Feature</th>
                ${corr.features
                  .map((f) => `<th><code>${escapeHtml(f)}</code></th>`)
                  .join("")}
              </tr>
            </thead>
            <tbody>
              ${corr.features
                .map(
                  (rowFeat, rIdx) => `
                <tr>
                  <td><strong><code>${escapeHtml(rowFeat)}</code></strong></td>
                  ${(corr.matrix[rIdx] || [])
                    .map((val) => {
                      const absV = Math.min(1, Math.abs(Number(val || 0)));
                      const bg =
                        val > 0.05
                          ? `rgba(13, 148, 136, ${(absV * 0.35).toFixed(2)})`
                          : val < -0.05
                          ? `rgba(225, 29, 72, ${(absV * 0.35).toFixed(2)})`
                          : "#ffffff";
                      return `<td class="xr-corr-cell" style="background:${bg}">${Number(
                        val || 0
                      ).toFixed(2)}</td>`;
                    })
                    .join("")}
                </tr>
              `
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>
    `
      : "";

  return `
    <section class="xr-card">
      <div class="xr-card-header">
        <div>
          <h2 class="xr-card-title">Dataset Exploration (EDA) — Distributions, 5-Number Summaries &amp; Correlation Matrix</h2>
          <p class="xr-card-desc">
            Computed across all ${eda.total_rows} records of the active dataset: 5-bin histograms, 5-number box-plot statistics (Min, Q1, Median, Q3, Max), categorical frequencies, and pairwise Pearson correlations.
          </p>
        </div>
      </div>

      ${
        numCardsHtml
          ? `<h3 class="xr-sub-heading">Numerical Feature Histograms &amp; 5-Number Box-Plot Statistics</h3>
             <div class="xr-metrics-grid">${numCardsHtml}</div>`
          : ""
      }

      ${
        catCardsHtml
          ? `<h3 class="xr-sub-heading" style="margin-top:1.15rem">Categorical Feature Frequency Distributions</h3>
             <div class="xr-metrics-grid">${catCardsHtml}</div>`
          : ""
      }

      ${corrHtml}
    </section>
  `;
}

// ---------------------------------------------------------------------------
// SCREEN 5 REDESIGN: PREDICTION OVERVIEW, GLOBAL IMPORTANCE & LOCAL DIVERGING ATTRIBUTION
// ---------------------------------------------------------------------------

function renderPredictionOverviewCard(r, selectedRecord) {
  if (!r) return "";
  const isCls = r.task_type === "classification";
  const primary = r.primary_prediction;
  const activeRecord = selectedRecord || primary;
  const risk = activeRecord?.risk_assessment || primary?.risk_assessment;
  const riskCategory = (risk?.category || (isCls ? "LOW RISK" : "NUMERICAL ESTIMATE")).toUpperCase();
  const sector = r.dataset_source?.sector || "General Risk";
  const sectorAccent = (typeof SECTOR_ACCENTS !== "undefined" && SECTOR_ACCENTS[sector]) || "#22D3EE";

  // Semantic Risk Colors
  let riskColor = "#10B981"; // Emerald
  let pillClass = "xr-risk-no";
  if (riskCategory.includes("HIGH")) {
    riskColor = "#E11D48"; // Crimson
    pillClass = "xr-risk-high";
  } else if (riskCategory.includes("MODERATE")) {
    riskColor = "#F97316"; // Orange
    pillClass = "xr-risk-moderate";
  } else if (riskCategory.includes("LOW")) {
    riskColor = "#EAB308"; // Yellow
    pillClass = "xr-risk-low";
  } else if (!isCls && !risk?.is_mapped) {
    riskColor = "#38BDF8"; // Sky Blue
    pillClass = "xr-risk-neutral";
  }

  // Gauge calculations
  let overviewGaugeHtml = "";
  let kpisHtml = "";

  if (isCls) {
    const { riskProbPct: riskPct, certaintyPct, adverseClass, winningClass } = resolveClassificationRiskAndCertainty(r, activeRecord);
    const hasRiskProb = riskPct !== null;
    const safePct = Math.max(0, Math.min(100, hasRiskProb ? riskPct : (certaintyPct ?? 0)));
    overviewGaugeHtml = renderSemiCircularRiskGaugeHtml({
      riskAssessment: risk,
      valueLabel: hasRiskProb ? `${riskPct.toFixed(1)}%` : (certaintyPct !== null ? `${certaintyPct.toFixed(1)}%` : "N/A"),
      subLabel: hasRiskProb ? "Risk Probability" : "Top Class Share",
      fillFraction: (hasRiskProb || certaintyPct !== null) ? safePct / 100 : null,
      ariaLabel: `Risk assessment gauge for ${riskCategory}`,
      lightBg: false,
      svgClass: "xr-semi-gauge-svg xr-gauge-svg",
    });

    kpisHtml = `
      <div class="xr-overview-kpi-grid">
        <div class="xr-overview-kpi-box">
          <span class="xr-overview-kpi-label">Model Risk Probability</span>
          <div class="xr-overview-kpi-value" style="color:${riskColor}">${hasRiskProb ? `${riskPct.toFixed(1)}%` : "N/A"}</div>
          <span class="xr-overview-kpi-sub">${adverseClass ? `Adverse class (${escapeHtml(adverseClass)})` : "Adverse class posterior"}</span>
        </div>
        <div class="xr-overview-kpi-box">
          <span class="xr-overview-kpi-label">Prediction Certainty</span>
          <div class="xr-overview-kpi-value" style="color:#FFF1F2">${certaintyPct !== null ? `${certaintyPct.toFixed(1)}%` : "N/A"}</div>
          <span class="xr-overview-kpi-sub">${winningClass ? `Winning class (${escapeHtml(winningClass)})` : "Winning class confidence"}</span>
        </div>
        <div class="xr-overview-kpi-box">
          <span class="xr-overview-kpi-label">Threshold Tier</span>
          <div class="xr-overview-kpi-value">${escapeHtml(riskCategory)}</div>
          <span class="xr-overview-kpi-sub">Domain risk classification</span>
        </div>
      </div>
    `;
  } else {
    // Regression: never invent a percentage or confidence
    const predValStr = formatExactNumericalPrediction(activeRecord?.predicted_value);
    const isInr = isInrMonetaryUnit(risk?.units, r?.target_column);
    const displayPredStr = isInr
      ? formatLocalizedRegressionOutput(activeRecord?.predicted_value, risk?.units, r?.target_column)
      : predValStr;
    const unitsStr = !isInr && risk?.units ? ` ${escapeHtml(risk.units)}` : "";

    overviewGaugeHtml = renderSemiCircularRiskGaugeHtml({
      riskAssessment: risk,
      valueLabel: displayPredStr,
      subLabel: isInr ? "Indian Rupee (INR)" : (risk?.units || "Continuous Output"),
      ariaLabel: `Regression risk gauge for ${riskCategory}`,
      lightBg: false,
      svgClass: "xr-semi-gauge-svg xr-gauge-svg",
    });

    kpisHtml = `
      <div class="xr-overview-kpi-grid">
        <div class="xr-overview-kpi-box">
          <span class="xr-overview-kpi-label">Predicted Numerical Value</span>
          <div class="xr-overview-kpi-value" style="color:${riskColor}">${escapeHtml(displayPredStr)}${unitsStr}</div>
          <span class="xr-overview-kpi-sub">Point regression estimate</span>
        </div>
        <div class="xr-overview-kpi-box">
          <span class="xr-overview-kpi-label">Holdout Test MAE</span>
          <div class="xr-overview-kpi-value" style="color:#FFF1F2">±${r.metrics?.mae !== undefined ? (isInr ? formatInrCurrency(Number(r.metrics.mae)) : formatIndianNumber(Number(Number(r.metrics.mae).toFixed(2)), { minFractionDigits: 2, maxFractionDigits: 2 })) : "N/A"}</div>
          <span class="xr-overview-kpi-sub">Mean absolute deviation</span>
        </div>
        <div class="xr-overview-kpi-box">
          <span class="xr-overview-kpi-label">Holdout R² Variance</span>
          <div class="xr-overview-kpi-value" style="color:#38BDF8">${r.metrics?.r2 !== undefined ? Number(r.metrics.r2).toFixed(4) : "N/A"}</div>
          <span class="xr-overview-kpi-sub">Goodness-of-fit indicator</span>
        </div>
      </div>
    `;
  }

  return `
    <section class="xr-overview-hero-card">
      ${overviewGaugeHtml}

      <div class="xr-overview-meta-col">
        <div class="xr-overview-top-row">
          <span class="xr-sector-tag" style="background:rgba(255,255,255,0.05);color:${sectorAccent};border-color:${sectorAccent}">
            ${escapeHtml(sector)}
          </span>
          <span class="xr-risk-pill ${pillClass}">
            ${escapeHtml(riskCategory)}
          </span>
          <span class="xr-badge xr-badge-accent">
            Task: ${escapeHtml(String(r.task_type).toUpperCase())}
          </span>
          <span class="xr-badge">
            Model: ${escapeHtml(String(r.model?.name || "Baseline").replace(/_/g, " "))}
          </span>
        </div>

        <h2 class="xr-overview-primary-title" style="color:${riskColor}">
          ${escapeHtml(riskCategory)}: Target <code>${escapeHtml(r.target_column)}</code>
        </h2>

        <p class="xr-overview-narrative">
          ${escapeHtml(risk?.mapping_basis || "Prediction computed by the verified XRisk machine learning pipeline.")}
        </p>

        ${kpisHtml}
      </div>
    </section>
  `;
}

function renderGlobalFeatureImportanceCard(explanation, r = null) {
  if (!explanation) return "";
  const importances = explanation.feature_importances || [];
  const isTreeImp =
    isTreeExplainabilityPayload(explanation, r) ||
    (importances.length > 0 &&
      importances.every(
        (f) =>
          f.signed_weight == null &&
          (!f.direction ||
            f.direction === "non_directional" ||
            f.direction === "impurity")
      ));

  if (importances.length === 0) {
    return `
      <div class="xr-feature-card">
        <div class="xr-feature-card-title">Global Feature Importance</div>
        <p style="color:#B9A5AB;font-size:0.85rem">No global feature weights available for this model run.</p>
      </div>
    `;
  }

  const maxImp = Math.max(...importances.map((f) => Number(f.importance || 0)), 0.01);

  const rowsHtml = importances.slice(0, 8).map((item, idx) => {
    const imp = Number(item.importance || 0);
    const pctVal = (imp * 100).toFixed(1);
    const barWidth = Math.max(6, Math.min(100, (imp / maxImp) * 100));

    if (isTreeImp) {
      return `
        <div class="xr-ranked-feature-row" title="${escapeHtml(item.plain_english || item.feature)}">
          <div class="xr-ranked-feature-top">
            <div style="display:flex;align-items:center">
              <span class="xr-ranked-rank-badge">#${idx + 1}</span>
              <span class="xr-ranked-name">${escapeHtml(item.feature)}</span>
            </div>
            <div style="display:flex;align-items:center;gap:0.5rem">
              <span class="xr-ranked-badge-imp">◆ Non-Directional Impurity</span>
              <strong style="color:#FFF1F2;font-size:0.84rem">${pctVal}%</strong>
            </div>
          </div>
          <div class="xr-ranked-bar-track" role="progressbar" aria-valuenow="${pctVal}" aria-valuemin="0" aria-valuemax="100" aria-label="${escapeHtml(item.feature)} impurity importance">
            <div class="xr-ranked-bar-fill-imp" style="width:${barWidth}%"></div>
          </div>
          <div class="xr-ranked-feature-meta">
            <span>Tree impurity weight: <code>${pctVal}%</code> (magnitude-only; no monotonic sign)</span>
            <span style="font-size:0.72rem;color:#B9A5AB">${escapeHtml(item.plain_english || "")}</span>
          </div>
        </div>
      `;
    }

    const isInc = item.direction === "positive" || item.direction === "increases_risk" || Number(item.signed_weight) > 0;
    const dirBadge = isInc
      ? `<span class="xr-ranked-badge-inc">▲ Increases Risk</span>`
      : `<span class="xr-ranked-badge-dec">▼ Mitigates Risk</span>`;
    const fillClass = isInc ? "xr-ranked-bar-fill-inc" : "xr-ranked-bar-fill-dec";
    const weightStr = item.signed_weight != null
      ? `${item.signed_weight >= 0 ? "+" : ""}${Number(item.signed_weight).toFixed(3)}`
      : "";

    return `
      <div class="xr-ranked-feature-row" title="${escapeHtml(item.plain_english || item.feature)}">
        <div class="xr-ranked-feature-top">
          <div style="display:flex;align-items:center">
            <span class="xr-ranked-rank-badge">#${idx + 1}</span>
            <span class="xr-ranked-name">${escapeHtml(item.feature)}</span>
          </div>
          <div style="display:flex;align-items:center;gap:0.5rem">
            ${dirBadge}
            <strong style="color:#FFF1F2;font-size:0.84rem">${pctVal}%</strong>
          </div>
        </div>
        <div class="xr-ranked-bar-track" role="progressbar" aria-valuenow="${pctVal}" aria-valuemin="0" aria-valuemax="100" aria-label="${escapeHtml(item.feature)} importance">
          <div class="${fillClass}" style="width:${barWidth}%"></div>
        </div>
        <div class="xr-ranked-feature-meta">
          <span>Standardized weight: <code>β = ${weightStr}</code></span>
          <span style="font-size:0.72rem;color:#B9A5AB">${escapeHtml(item.plain_english || "")}</span>
        </div>
      </div>
    `;
  }).join("");

  return `
    <div class="xr-feature-card">
      <div class="xr-feature-card-title">
        <span>${
          isTreeImp
            ? "Global Feature Importance (Tree Ensemble Impurity)"
            : "Global Feature Importance (Standardized Coefficients)"
        }</span>
        <span style="font-size:0.75rem;font-weight:600;color:#B9A5AB">${
          isTreeImp ? "Non-Directional Magnitude Ranking" : "Ranked by Relative Impact"
        }</span>
      </div>
      <div class="xr-feature-card-subtitle">
        ${
          isTreeImp
            ? "Aggregated split impurity reduction across decision trees. Tree importances reflect feature influence magnitude only — inspect SHAP or LIME tabs for directional local impact."
            : "Normalized |β_j| across active tabular features. Direction indicates whether higher values drive or mitigate model-assessed risk."
        }
      </div>
      ${renderHorizontalImportanceSvgHtml(importances, {
        mode: isTreeImp ? "tree_impurity" : "coefficients",
        maxItems: 8,
        ariaLabel: isTreeImp
          ? "Tree Ensemble Global Impurity Bar Chart"
          : "Global Feature Importance Horizontal Bar Chart",
      })}
      <div>
        ${rowsHtml}
      </div>
    </div>
  `;
}

function renderLocalAttributionCard(r, selectedRecord, selectedIdx, predictions, primary) {
  const isTree = isTreeExplainabilityPayload(r?.explanation, r);
  const activeRecord = selectedRecord || primary;
  const factors = activeRecord?.top_factors || [];

  const maxContrib = Math.max(...factors.map((f) => Math.abs(Number(f.contribution) || 0)), 0.05);

  const factorRowsHtml = factors.length === 0
    ? `
      <div style="padding:1.5rem;text-align:center;color:#B9A5AB;font-size:0.86rem;background:rgba(43,25,33,0.4);border-radius:6px">
        ${
          isTree
            ? "Tree ensembles evaluate non-linear splits rather than single linear z_j·β_j weights. Switch to <strong>SHAP (TreeExplainer)</strong> or <strong>LIME</strong> tabs above to inspect directional local attributions."
            : "No instance-level factor attributions returned for this profile."
        }
      </div>
    `
    : factors.slice(0, 6).map((f) => {
        const c = Number(f.contribution || 0);
        const isPos = c > 0;
        const isNeg = c < 0;
        const widthPct = Math.max(4, Math.min(46, (Math.abs(c) / maxContrib) * 46));
        const valStr = activeRecord?.input_features?.[f.feature] !== undefined
          ? `Value: ${activeRecord.input_features[f.feature]}`
          : "";

        return `
          <div class="xr-diverging-row" title="${escapeHtml(f.plain_english || `${f.feature}: ${c}`)}">
            <div class="xr-diverging-header">
              <span class="xr-diverging-title">${escapeHtml(f.feature)}</span>
              ${valStr ? `<span class="xr-diverging-input-val">${escapeHtml(valStr)}</span>` : ""}
            </div>
            <div class="xr-diverging-axis-track" role="img" aria-label="${escapeHtml(f.feature)} contribution ${c.toFixed(3)}">
              <div class="xr-diverging-center-line"></div>
              <div class="xr-diverging-zero-marker">0.0</div>
              ${
                isNeg
                  ? `<div class="xr-diverging-bar-neg" style="width:${widthPct}%"></div>
                     <span class="xr-diverging-val-text left">${c.toFixed(3)}</span>`
                  : isPos
                  ? `<div class="xr-diverging-bar-pos" style="width:${widthPct}%"></div>
                     <span class="xr-diverging-val-text right">+${c.toFixed(3)}</span>`
                  : `<span class="xr-diverging-val-text right" style="color:#B9A5AB">0.000</span>`
              }
            </div>
            <div class="xr-diverging-desc">
              ${escapeHtml(f.plain_english || (isPos ? "Pushes prediction toward higher risk" : "Pushes prediction toward lower risk"))}
            </div>
          </div>
        `;
      }).join("");

  return `
    <div class="xr-feature-card">
      <div class="xr-feature-card-title">
        <span>Instance-Level Diverging Feature Attribution</span>
        <span style="font-size:0.75rem;font-weight:600;color:#B9A5AB">${isTree ? "Tree Threshold / Local Reference" : "Zero-Centered (z_j · β_j)"}</span>
      </div>
      <div class="xr-feature-card-subtitle">
        Directional contribution of individual input values towards higher risk (Crimson) versus lower risk (Cyan).
      </div>

      <div style="margin-bottom:1rem;padding-bottom:0.85rem;border-bottom:1px solid rgba(72,35,47,0.8)">
        <label for="xr-instance-select" style="font-size:0.78rem;font-weight:700;color:#FFF1F2;display:block;margin-bottom:0.35rem">
          Select Prediction Instance to Explain:
        </label>
        <select id="xr-instance-select" class="xr-select" style="width:100%;max-width:100%;min-width:0;font-size:0.82rem;box-sizing:border-box">
          ${
            primary
              ? `<option value="-1" ${selectedIdx === -1 ? "selected" : ""}>
                  ★ Step 2 Input Record — Pred: ${escapeHtml(r.task_type === "classification" ? primary.predicted_class : primary.predicted_value)} (${escapeHtml(primary.risk_assessment?.category || "")})
                </option>`
              : ""
          }
          ${predictions
            .map(
              (p, idx) =>
                `<option value="${idx}" ${idx === selectedIdx ? "selected" : ""}>
                  Holdout Row #${p.row_index} — Pred: ${escapeHtml(r.task_type === "classification" ? p.predicted_class : p.predicted_value)} (Actual: ${escapeHtml(r.task_type === "classification" ? p.actual_class : p.actual_value)})
                </option>`
            )
            .join("")}
        </select>
      </div>

      <div class="xr-diverging-chart-wrap">
        ${
          factors.length > 0
            ? renderDivergingAttributionSvgHtml(factors, {
                maxItems: 6,
                decimals: 3,
                zeroLabel: "0.0 Baseline",
                negativeLabel: "Mitigates Risk",
                positiveLabel: "Risk Drivers",
                ariaLabel: "Instance-Level Diverging Feature Contribution Chart",
              })
            : ""
        }
        <div class="xr-diverging-legend-row">
          <span class="xr-diverging-legend-neg">← Mitigating Factors (Reduces Risk)</span>
          <span class="xr-diverging-legend-zero">[ 0.0 Center Baseline ]</span>
          <span class="xr-diverging-legend-pos">Risk Drivers (Increases Risk) →</span>
        </div>
        ${factorRowsHtml}
      </div>

      <div class="xr-baseline-note-box">
        ${
          isTree
            ? `<strong>Tree Model Attribution Note:</strong> Tree ensembles use non-linear threshold splits across decision trees rather than linear dot products. Local directional forces for individual predictions are computed honestly via <strong>SHAP TreeExplainer</strong> and <strong>LIME</strong>.`
            : `<strong>Baseline / Intercept Note:</strong> Standardized linear regression and logistic log-odds models calculate individual prediction contributions (z_j · β_j) centered at zero (the sample mean μ_j = 0). Factors are shown as zero-centered diverging forces; they represent independent linear additive contributions rather than sequential waterfall steps.`
        }
      </div>
    </div>
  `;
}

function renderExplanationSummaryCard(explanation, selectedRecord) {
  if (!explanation) return "";
  const summaryText = explanation.plain_language_summary || "The prediction is explained by linear standardized feature associations.";
  const disclaimerText = explanation.causal_disclaimer || "Feature importances reflect statistical associations within the fitted model and do not establish clinical or financial causation.";
  const limitations = explanation.limitations || [];

  const factors = selectedRecord?.top_factors || [];
  const riskDrivers = factors.filter((f) => Number(f.contribution) > 0).slice(0, 3);
  const mitigators = factors.filter((f) => Number(f.contribution) < 0).slice(0, 3);

  return `
    <section class="xr-card" style="margin-top:1.5rem">
      <div class="xr-card-header">
        <div>
          <h2 class="xr-card-title">Executive Explanation Summary &amp; Methodological Governance</h2>
          <p class="xr-card-desc">
            Algorithmic interpretation of model predictions, key directional drivers, and strict scientific safeguards.
          </p>
        </div>
      </div>

      <div style="font-size:0.92rem;color:#FFF1F2;line-height:1.55;background:#2B1921;border:1px solid #48232F;border-radius:6px;padding:1rem 1.25rem;margin-bottom:1.25rem">
        <strong>Prediction Synthesis:</strong> ${escapeHtml(summaryText)}
      </div>

      <div class="xr-summary-driver-grid">
        <div class="xr-driver-box pos">
          <div class="xr-driver-header pos">
            <span>▲ Primary Risk Drivers (Higher Exposure)</span>
          </div>
          ${
            riskDrivers.length > 0
              ? riskDrivers.map((d) => `
                <div class="xr-driver-item">
                  <strong>${escapeHtml(d.feature)}</strong> (+${Number(d.contribution).toFixed(3)}):
                  <span style="color:#B9A5AB">${escapeHtml(d.plain_english || "Increases predicted risk.")}</span>
                </div>
              `).join("")
              : `<div style="font-size:0.82rem;color:#B9A5AB">No major positive risk drivers detected for this record.</div>`
          }
        </div>

        <div class="xr-driver-box neg">
          <div class="xr-driver-header neg">
            <span>▼ Primary Mitigating Factors (Protective)</span>
          </div>
          ${
            mitigators.length > 0
              ? mitigators.map((d) => `
                <div class="xr-driver-item">
                  <strong>${escapeHtml(d.feature)}</strong> (${Number(d.contribution).toFixed(3)}):
                  <span style="color:#B9A5AB">${escapeHtml(d.plain_english || "Reduces predicted risk.")}</span>
                </div>
              `).join("")
              : `<div style="font-size:0.82rem;color:#B9A5AB">No major protective/mitigating factors detected for this record.</div>`
          }
        </div>
      </div>

      <div class="xr-explain-callout-info">
        <span style="font-weight:900;font-size:1.15rem;color:#FB7185">⚠</span>
        <div>
          <strong style="color:#FFF1F2">Important Methodological Disclaimer (Association vs. Causation):</strong>
          <div style="color:#B9A5AB;margin-top:0.25rem">${escapeHtml(disclaimerText)}</div>
        </div>
      </div>

      ${
        limitations.length > 0
          ? `
          <div style="background:#180F14;border:1px solid #48232F;border-radius:6px;padding:1rem 1.25rem">
            <span style="font-size:0.8rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:#FFF1F2;display:block;margin-bottom:0.4rem">
              Model Framework Assumptions &amp; Scientific Limitations
            </span>
            <ul class="xr-limitations-list-clean">
              ${limitations.map((lim) => `<li>${escapeHtml(lim)}</li>`).join("")}
            </ul>
          </div>
        `
          : ""
      }
    </section>
  `;
}

function renderInstanceSelectorBox(r, selectedIdx, predictions, primary, isLimeContext = false) {
  return `
    <div style="margin-bottom:1rem;padding-bottom:0.85rem;border-bottom:1px solid rgba(72,35,47,0.8)">
      <label for="xr-instance-select" style="font-size:0.78rem;font-weight:700;color:#FFF1F2;display:block;margin-bottom:0.35rem">
        Select Prediction Instance to Explain:
      </label>
      <select id="xr-instance-select" class="xr-select" style="width:100%;max-width:100%;min-width:0;font-size:0.82rem;box-sizing:border-box">
        ${
          primary
            ? `<option value="-1" ${selectedIdx === -1 ? "selected" : ""}>
                ★ Step 2 Input Record — Pred: ${escapeHtml(r.task_type === "classification" ? primary.predicted_class : primary.predicted_value)} (${escapeHtml(primary.risk_assessment?.category || "")})${isLimeContext ? " [LIME Primary Target]" : ""}
              </option>`
            : ""
        }
        ${predictions
          .map(
            (p, idx) =>
              `<option value="${idx}" ${idx === selectedIdx ? "selected" : ""}>
                Holdout Row #${p.row_index} — Pred: ${escapeHtml(r.task_type === "classification" ? p.predicted_class : p.predicted_value)} (Actual: ${escapeHtml(r.task_type === "classification" ? p.actual_class : p.actual_value)})${isLimeContext ? " [SHAP &amp; Coeff Only]" : ""}
              </option>`
          )
          .join("")}
      </select>
    </div>
  `;
}

function getExplainabilityMethodStatuses(r, selectedRecord, isCustomSelected) {
  const explanation = r?.explanation || {};
  const primary = r?.primary_prediction || null;

  const hasCoeff = Array.isArray(explanation.feature_importances) && explanation.feature_importances.length > 0;

  const shapMeta = explanation.shap || null;
  const shapInstance = selectedRecord?.shap_explanation || null;
  const shapOk = Boolean(
    shapMeta &&
    shapMeta.status === "ok" &&
    (!shapInstance || shapInstance.status === "ok")
  );
  const shapExplainerLabel =
    shapMeta?.explainer ||
    (isTreeExplainabilityPayload(r) ? "TreeExplainer" : "LinearExplainer");
  const shapReason =
    shapMeta?.reason ||
    shapInstance?.reason ||
    `SHAP ${shapExplainerLabel} payload is not available for this prediction run.`;

  const limeMeta = explanation.lime || null;
  const limePrimary = primary?.lime_explanation || null;
  const limeOk = Boolean(
    limeMeta &&
    limeMeta.status === "ok" &&
    limePrimary &&
    limePrimary.status === "ok"
  );
  const limeReason =
    limeMeta?.reason ||
    limePrimary?.reason ||
    "LIME LimeTabularExplainer payload is not available for this prediction run.";

  return {
    coefficients: {
      available: hasCoeff,
      label: hasCoeff ? "Available" : "Unavailable",
      pillClass: hasCoeff ? "ok" : "unavailable",
      reason: hasCoeff ? "" : "Standardized model coefficients are missing from this payload.",
    },
    shap: {
      available: shapOk,
      label: shapOk ? "Available" : "Unavailable",
      pillClass: shapOk ? "ok" : "unavailable",
      reason: shapReason,
    },
    lime: {
      available: limeOk,
      isHoldoutMismatch: limeOk && !isCustomSelected,
      label: !limeOk
        ? "Unavailable"
        : isCustomSelected
        ? "Primary Only"
        : "Primary Only · Holdout N/A",
      pillClass: !limeOk ? "unavailable" : isCustomSelected ? "primary-only" : "scope-muted",
      reason: limeReason,
    },
  };
}

function renderExplainabilityMethodSelector(r, statuses, activeMethod) {
  const isCls = r.task_type === "classification";
  const isTree = isTreeExplainabilityPayload(r);
  const shapMeta = r.explanation?.shap;
  const limeMeta = r.explanation?.lime;
  const shapExplainerName =
    shapMeta?.explainer || (isTree ? "TreeExplainer" : "LinearExplainer");
  const isTreeShap = shapExplainerName === "TreeExplainer";
  const shapSpace = shapMeta?.target_space || (isCls ? "log_odds" : "target_units");
  const posCls =
    shapMeta?.positive_class ||
    limeMeta?.positive_class ||
    r.metrics?.positive_class ||
    r.primary_prediction?.risk_assessment?.positive_risk_class ||
    null;
  const units = r.primary_prediction?.risk_assessment?.units;

  const shapClsDesc =
    shapSpace === "probability"
      ? `class <strong>probability</strong> for adverse class <code>${escapeHtml(posCls || "positive_class")}</code>`
      : `binary <strong>log-odds</strong> toward adverse class <code>${escapeHtml(posCls || "positive_class")}</code>`;

  const targetSpaceBannerHtml = isCls
    ? `
      <div class="xr-xai-space-banner cls">
        <div>
          <strong>Classification Attribution Space:</strong>
          SHAP (${escapeHtml(shapExplainerName)}) decomposes ${shapClsDesc}; LIME approximates local class <strong>probability</strong> around the primary prediction; ${isTree ? "Model Importance shows unsigned <strong>non-directional tree split share</strong>" : "Coefficient-Based shows standardized weights (<code>z_j · β_j</code>)"}.
        </div>
        <span class="xr-badge xr-badge-accent">Positive Risk Class: ${escapeHtml(posCls || "Resolved Adverse Class")}</span>
      </div>
    `
    : `
      <div class="xr-xai-space-banner reg">
        <div>
          <strong>Regression Attribution Space:</strong>
          SHAP (${escapeHtml(shapExplainerName)}) &amp; LIME decompose predictions directly in <strong>target units</strong> (<code>${escapeHtml(r.target_column)}${units ? ` · ${escapeHtml(units)}` : ""}</code>), never class probabilities or log-odds.
        </div>
        <span class="xr-badge">Target Units: ${escapeHtml(units || r.target_column)}</span>
      </div>
    `;

  const fallbackHtml = state.xaiFallbackNotice
    ? `
      <div class="xr-xai-fallback-banner" role="status">
        <div>
          <strong>Graceful Fallback Active:</strong> ${escapeHtml(state.xaiFallbackNotice)}
        </div>
        <button type="button" class="xr-btn-secondary xr-btn-sm" data-dismiss-xai-fallback="1">
          Dismiss
        </button>
      </div>
    `
    : "";

  return `
    <section class="xr-xai-method-panel" aria-label="Explainability Method Selection">
      <div class="xr-xai-method-header">
        <div>
          <h2 class="xr-xai-method-title">Explainability Methods Studio</h2>
          <p class="xr-xai-method-sub">
            Switch between ${isTree ? "non-directional tree feature importance" : "standardized model coefficients"}, exact ${escapeHtml(shapExplainerName)} SHAP attributions, and primary-instance LIME surrogate explanations.
          </p>
        </div>
        <div style="display:flex;gap:0.4rem;flex-wrap:wrap;align-items:center">
          <span class="xr-model-pill">${escapeHtml(formatModelDisplayName(r?.model?.name))}</span>
          <span class="xr-badge">${isCls ? (shapSpace === "probability" ? "Class Probabilities / Log-Odds" : "Log-Odds / Probabilities") : "Regression Target Units"}</span>
        </div>
      </div>

      <div class="xr-xai-method-tabs" role="tablist" aria-label="Explanation methods">
        <button
          type="button"
          role="tab"
          aria-selected="${activeMethod === "coefficients" ? "true" : "false"}"
          class="xr-xai-method-tab ${activeMethod === "coefficients" ? "active" : ""}"
          data-xai-method="coefficients"
        >
          <div class="xr-xai-tab-top">
            <span class="xr-xai-tab-name">${isTree ? "1. Tree Feature Importance" : "1. Coefficient-Based"}</span>
            <span class="xr-xai-status-pill ${statuses.coefficients.pillClass}">${escapeHtml(statuses.coefficients.label)}</span>
          </div>
          <span class="xr-xai-tab-desc">
            ${isTree ? "Non-directional ensemble split impurity share (no fabricated linear weights)." : "Standardized global weights &amp; zero-centered linear contributions (fallback baseline)."}
          </span>
        </button>

        <button
          type="button"
          role="tab"
          aria-selected="${activeMethod === "shap" ? "true" : "false"}"
          class="xr-xai-method-tab ${activeMethod === "shap" ? "active" : ""}"
          data-xai-method="shap"
        >
          <div class="xr-xai-tab-top">
            <span class="xr-xai-tab-name">${isTreeShap ? "2. SHAP (TreeExplainer)" : "2. SHAP (LinearExplainer)"}</span>
            <span class="xr-xai-status-pill ${statuses.shap.pillClass}">${escapeHtml(statuses.shap.label)}</span>
          </div>
          <span class="xr-xai-tab-desc">
            Exact additive Shapley attribution (${isCls ? (shapSpace === "probability" ? "class probability" : "log-odds") : "target units"}) for global, primary &amp; holdout rows.
          </span>
        </button>

        <button
          type="button"
          role="tab"
          aria-selected="${activeMethod === "lime" ? "true" : "false"}"
          class="xr-xai-method-tab ${activeMethod === "lime" ? "active" : ""}"
          data-xai-method="lime"
        >
          <div class="xr-xai-tab-top">
            <span class="xr-xai-tab-name">3. LIME (Local Surrogate)</span>
            <span class="xr-xai-status-pill ${statuses.lime.pillClass}">${escapeHtml(statuses.lime.label)}</span>
          </div>
          <span class="xr-xai-tab-desc">
            Pre-encoded domain perturbations, readable threshold rules &amp; local R² for Primary Prediction only.
          </span>
        </button>
      </div>

      ${targetSpaceBannerHtml}
      ${fallbackHtml}
    </section>
  `;
}

function renderDivergingFactorRows(factors, activeRecord, emptyMsg, decimals = 4, includeRuleChip = false) {
  if (!factors || factors.length === 0) {
    return `
      <div style="padding:1.5rem;text-align:center;color:#B9A5AB;font-size:0.86rem;background:rgba(43,25,33,0.4);border-radius:6px">
        ${escapeHtml(emptyMsg)}
      </div>
    `;
  }
  const maxContrib = Math.max(...factors.map((f) => Math.abs(Number(f.contribution) || 0)), 0.005);
  return factors.slice(0, 8).map((f) => {
    const c = Number(f.contribution || 0);
    const isPos = c > 0;
    const isNeg = c < 0;
    const widthPct = Math.max(4, Math.min(46, (Math.abs(c) / maxContrib) * 46));
    const valStr = activeRecord?.input_features?.[f.feature] !== undefined
      ? `Value: ${activeRecord.input_features[f.feature]}`
      : "";
    const impactBadge = isPos
      ? `<span class="xr-ranked-badge-inc">▲ +Impact</span>`
      : isNeg
      ? `<span class="xr-ranked-badge-dec">▼ −Impact</span>`
      : `<span class="xr-badge">0 Neutral</span>`;

    return `
      <div class="xr-diverging-row" title="${escapeHtml(f.plain_english || `${f.feature}: ${c}`)}">
        <div class="xr-diverging-header" style="flex-wrap:wrap;gap:0.4rem">
          <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap">
            <span class="xr-diverging-title">${escapeHtml(f.feature)}</span>
            ${includeRuleChip && f.rule ? `<code class="xr-xai-rule-chip">${escapeHtml(f.rule)}</code>` : ""}
            ${impactBadge}
          </div>
          ${valStr ? `<span class="xr-diverging-input-val">${escapeHtml(valStr)}</span>` : ""}
        </div>
        <div class="xr-diverging-axis-track" role="img" aria-label="${escapeHtml(f.feature)} contribution ${c.toFixed(decimals)}">
          <div class="xr-diverging-center-line"></div>
          <div class="xr-diverging-zero-marker">0.0</div>
          ${
            isNeg
              ? `<div class="xr-diverging-bar-neg" style="width:${widthPct}%"></div>
                 <span class="xr-diverging-val-text left">${c.toFixed(decimals)}</span>`
              : isPos
              ? `<div class="xr-diverging-bar-pos" style="width:${widthPct}%"></div>
                 <span class="xr-diverging-val-text right">+${c.toFixed(decimals)}</span>`
              : `<span class="xr-diverging-val-text right" style="color:#B9A5AB">${(0).toFixed(decimals)}</span>`
          }
        </div>
        <div class="xr-diverging-desc">
          ${escapeHtml(f.plain_english || "")}
        </div>
      </div>
    `;
  }).join("");
}

function renderShapExplainabilitySection(r, selectedRecord, selectedIdx, predictions, primary) {
  const shapMeta = r.explanation?.shap;
  const shapInst = selectedRecord?.shap_explanation || null;
  const isCls = r.task_type === "classification";
  const isTree = isTreeExplainabilityPayload(r);
  const explainerLabel =
    shapMeta?.explainer || (isTree ? "TreeExplainer" : "LinearExplainer");
  const isTreeShap = explainerLabel === "TreeExplainer" || isTree;

  if (!shapMeta || shapMeta.status !== "ok" || (shapInst && shapInst.status !== "ok")) {
    const reason =
      shapMeta?.reason ||
      shapInst?.reason ||
      `SHAP ${explainerLabel} payload is unavailable for this prediction.`;
    return `
      <section class="xr-xai-state-card error">
        <h3 style="color:#FFF1F2;margin-top:0">${isTreeShap ? "SHAP TreeExplainer Unavailable" : "SHAP LinearExplainer Unavailable"}</h3>
        <p style="color:#FDA4AF;font-size:0.88rem;max-width:640px;margin:0.5rem auto 1rem">
          ${escapeHtml(reason)}
        </p>
        <p style="color:#B9A5AB;font-size:0.82rem;max-width:600px;margin:0 auto 1.25rem">
          XRisk never fabricates Shapley attributions. Fall back safely to ${isTree ? "non-directional tree feature importance or LIME local explanations" : "standardized model coefficient attribution"} without losing any prediction metrics.
        </p>
        <button type="button" class="xr-btn-royal" data-xai-method="coefficients">
          ${isTree ? "Fall Back to Tree Feature Importance →" : "Fall Back to Coefficient-Based Explanation →"}
        </button>
      </section>
    `;
  }

  const globalList = shapMeta.global_importances || [];
  const maxImp = Math.max(...globalList.map((f) => Number(f.importance || 0)), 0.01);
  const posCls = shapMeta.positive_class || r.metrics?.positive_class || null;
  const targetSpace = shapInst?.target_space || shapMeta.target_space || (isCls ? "log_odds" : "target_units");
  const spaceTitle =
    targetSpace === "probability"
      ? `Classification · Probability (${posCls || "adverse"})`
      : targetSpace === "log_odds"
      ? `Classification · Log-Odds (${posCls || "adverse"})`
      : targetSpace === "class_logit"
      ? `Classification · Class Logit (${posCls || "adverse"})`
      : `Regression · Target Units (${r.target_column})`;

  const globalRowsHtml = globalList.length === 0
    ? `<p style="color:#B9A5AB;font-size:0.85rem">No global SHAP importances recorded.</p>`
    : globalList.slice(0, 8).map((item, idx) => {
        const imp = Number(item.importance || 0);
        const pctVal = (imp * 100).toFixed(1);
        const barWidth = Math.max(6, Math.min(100, (imp / maxImp) * 100));
        const isCat = item.direction === "categorical_group";
        const isNonLin = item.direction === "non_linear";
        const isPos = item.direction === "positive";
        const isNeg = item.direction === "negative";
        const badge = isCat
          ? `<span class="xr-ranked-badge-cat">◆ Categorical Group</span>`
          : isNonLin
          ? `<span class="xr-ranked-badge-cat">◆ Non-Linear Effect</span>`
          : isPos
          ? `<span class="xr-ranked-badge-inc">▲ Positive Shift</span>`
          : isNeg
          ? `<span class="xr-ranked-badge-dec">▼ Negative Shift</span>`
          : `<span class="xr-badge">Neutral</span>`;
        const fillCls = (isCat || isNonLin)
          ? "xr-ranked-bar-fill-cat"
          : isPos
          ? "xr-ranked-bar-fill-inc"
          : "xr-ranked-bar-fill-dec";
        const signedMean = item.signed_mean_shap != null
          ? `${item.signed_mean_shap >= 0 ? "+" : ""}${Number(item.signed_mean_shap).toFixed(4)}`
          : "0.0000";

        return `
          <div class="xr-ranked-feature-row" title="${escapeHtml(item.plain_english || item.feature)}">
            <div class="xr-ranked-feature-top">
              <div style="display:flex;align-items:center">
                <span class="xr-ranked-rank-badge">#${idx + 1}</span>
                <span class="xr-ranked-name">${escapeHtml(item.feature)}</span>
              </div>
              <div style="display:flex;align-items:center;gap:0.5rem">
                ${badge}
                <strong style="color:#FFF1F2;font-size:0.84rem">${pctVal}%</strong>
              </div>
            </div>
            <div class="xr-ranked-bar-track" role="progressbar" aria-valuenow="${pctVal}" aria-valuemin="0" aria-valuemax="100" aria-label="${escapeHtml(item.feature)} SHAP share">
              <div class="${fillCls}" style="width:${barWidth}%"></div>
            </div>
            <div class="xr-ranked-feature-meta" style="flex-wrap:wrap;gap:0.35rem">
              <span>Mean |SHAP|: <code>${Number(item.mean_abs_shap ?? 0).toFixed(4)}</code> · Mean Δ: <code>${signedMean}</code></span>
              <span style="font-size:0.72rem;color:#B9A5AB">${escapeHtml(item.plain_english || "")}</span>
            </div>
          </div>
        `;
      }).join("");

  const localFactors = shapInst?.top_factors || [];
  const baseVal = shapInst?.base_value ?? shapMeta.base_value;
  const predVal = shapInst?.prediction_value;
  const addErr = shapInst?.additivity_error;

  const shapDriversPos = localFactors.filter((f) => Number(f.contribution) > 0).slice(0, 3);
  const shapDriversNeg = localFactors.filter((f) => Number(f.contribution) < 0).slice(0, 3);

  return `
    <div class="xr-xai-telemetry-grid">
      <div class="xr-xai-telemetry-box">
        <span class="xr-xai-telemetry-label">SHAP Explainer</span>
        <div class="xr-xai-telemetry-val">${escapeHtml(shapMeta.explainer || explainerLabel)}</div>
        <span class="xr-xai-telemetry-sub">${escapeHtml(shapMeta.background_sample_count ?? 0)} train-only ${shapMeta.feature_perturbation === "tree_path_dependent" ? "TreeSHAP paths" : "background rows"}</span>
      </div>
      <div class="xr-xai-telemetry-box">
        <span class="xr-xai-telemetry-label">Output Scale</span>
        <div class="xr-xai-telemetry-val" style="font-size:0.9rem">${escapeHtml(spaceTitle)}</div>
        <span class="xr-xai-telemetry-sub">${targetSpace === "probability" ? "Additive probability shifts" : isCls ? "Exact additive log-odds units" : "Direct predicted target units"}</span>
      </div>
      <div class="xr-xai-telemetry-box">
        <span class="xr-xai-telemetry-label">Baseline E[f(X)] → Output f(x)</span>
        <div class="xr-xai-telemetry-val">${baseVal != null ? Number(baseVal).toFixed(4) : "N/A"} → ${predVal != null ? Number(predVal).toFixed(4) : "N/A"}</div>
        <span class="xr-xai-telemetry-sub">Exact sum: E[f(X)] + Σφ_j</span>
      </div>
      <div class="xr-xai-telemetry-box">
        <span class="xr-xai-telemetry-label">Additivity Check</span>
        <div class="xr-xai-telemetry-val" style="color:#34D399">${addErr != null ? Number(addErr).toFixed(6) : "N/A"}</div>
        <span class="xr-xai-telemetry-sub">${isTreeShap ? "Exact TreeSHAP reconstruction error" : "Exact linear reconstruction error"}</span>
      </div>
    </div>

    <section class="xr-explain-proto-grid">
      <div class="xr-feature-card">
        <div class="xr-feature-card-title">
          <span>Global SHAP Feature Importance (mean |φ_j|)</span>
          <span style="font-size:0.75rem;font-weight:600;color:#B9A5AB">${shapMeta.feature_perturbation === "tree_path_dependent" ? "TreeSHAP Train Split" : "Interventional Train Split"}</span>
        </div>
        <div class="xr-feature-card-subtitle">
          Aggregated from encoded features back to original source columns (${targetSpace === "probability" ? `probability impact for '${escapeHtml(posCls || "adverse")}'` : isCls ? `log-odds impact for '${escapeHtml(posCls || "adverse")}'` : `impact in '${escapeHtml(r.target_column)}' units`}).
        </div>
        ${
          globalList.length > 0
            ? renderHorizontalImportanceSvgHtml(globalList, {
                mode: "shap_global",
                maxItems: 8,
                ariaLabel: "Global SHAP Feature Importance Chart",
              })
            : ""
        }
        <div>
          ${globalRowsHtml}
        </div>
      </div>

      <div class="xr-feature-card">
        <div class="xr-feature-card-title">
          <span>Local SHAP Feature Contributions (φ_j)</span>
          <span style="font-size:0.75rem;font-weight:600;color:#B9A5AB">${targetSpace === "probability" ? "Probability Shifts" : isCls ? "Log-Odds Shifts" : "Target-Unit Shifts"}</span>
        </div>
        <div class="xr-feature-card-subtitle">
          Per-feature Shapley contributions relative to baseline <code>E[f(X)] = ${baseVal != null ? Number(baseVal).toFixed(4) : "N/A"}</code>.
        </div>

        ${renderInstanceSelectorBox(r, selectedIdx, predictions, primary, false)}

        <div class="xr-diverging-chart-wrap">
          ${
            localFactors.length > 0
              ? renderDivergingAttributionSvgHtml(localFactors, {
                  maxItems: 8,
                  decimals: 4,
                  zeroLabel: "Base E[f(X)]",
                  negativeLabel: "Negative Shift (−φ_j)",
                  positiveLabel: "Positive Shift (+φ_j)",
                  ariaLabel: "Local SHAP Positive and Negative Contribution Chart",
                })
              : ""
          }
          <div class="xr-diverging-legend-row">
            <span class="xr-diverging-legend-neg">← Negative Impact (−φ_j)</span>
            <span class="xr-diverging-legend-zero">[ Base E[f(X)] ]</span>
            <span class="xr-diverging-legend-pos">Positive Impact (+φ_j) →</span>
          </div>
          ${renderDivergingFactorRows(
            localFactors,
            selectedRecord,
            "No local SHAP contributions recorded for this instance.",
            4,
            false
          )}
        </div>

        <div class="xr-baseline-note-box">
          <strong>Shapley Additivity Guarantee:</strong>
          Base expectation (<code>${baseVal != null ? Number(baseVal).toFixed(4) : "N/A"}</code>) + sum of all feature Shapley values (<code>φ_j</code>) reconstructs exact model output (<code>${predVal != null ? Number(predVal).toFixed(4) : "N/A"}</code>) with residual <code>${addErr != null ? Number(addErr).toFixed(6) : "0.000000"}</code>.
        </div>
      </div>
    </section>

    <section class="xr-card" style="margin-top:1.5rem">
      <div class="xr-card-header">
        <div>
          <h2 class="xr-card-title">SHAP Local Driver Breakdown</h2>
          <p class="xr-card-desc">
            Strongest upward (+φ_j) and downward (−φ_j) Shapley forces for the selected prediction record.
          </p>
        </div>
      </div>
      <div class="xr-summary-driver-grid">
        <div class="xr-driver-box pos">
          <div class="xr-driver-header pos">▲ Top Positive SHAP Contributors</div>
          ${
            shapDriversPos.length > 0
              ? shapDriversPos.map((d) => `
                  <div class="xr-driver-item">
                    <strong>${escapeHtml(d.feature)}</strong> (+${Number(d.contribution).toFixed(4)}):
                    <span style="color:#B9A5AB">${escapeHtml(d.plain_english || "")}</span>
                  </div>
                `).join("")
              : `<div style="font-size:0.82rem;color:#B9A5AB">No positive SHAP shifts for this instance.</div>`
          }
        </div>
        <div class="xr-driver-box neg">
          <div class="xr-driver-header neg">▼ Top Negative SHAP Contributors</div>
          ${
            shapDriversNeg.length > 0
              ? shapDriversNeg.map((d) => `
                  <div class="xr-driver-item">
                    <strong>${escapeHtml(d.feature)}</strong> (${Number(d.contribution).toFixed(4)}):
                    <span style="color:#B9A5AB">${escapeHtml(d.plain_english || "")}</span>
                  </div>
                `).join("")
              : `<div style="font-size:0.82rem;color:#B9A5AB">No negative SHAP shifts for this instance.</div>`
          }
        </div>
      </div>
    </section>
  `;
}

function renderLimeExplainabilitySection(r, selectedRecord, selectedIdx, predictions, primary, isCustomSelected) {
  const limeMeta = r.explanation?.lime;
  const limePrimary = primary?.lime_explanation || null;
  const isCls = r.task_type === "classification";

  if (!limeMeta || limeMeta.status !== "ok" || !limePrimary || limePrimary.status !== "ok") {
    const reason = limeMeta?.reason || limePrimary?.reason || "LIME LimeTabularExplainer payload is unavailable for this prediction.";
    return `
      <section class="xr-xai-state-card error">
        <h3 style="color:#FFF1F2;margin-top:0">LIME Local Surrogate Unavailable</h3>
        <p style="color:#FDA4AF;font-size:0.88rem;max-width:640px;margin:0.5rem auto 1rem">
          ${escapeHtml(reason)}
        </p>
        <p style="color:#B9A5AB;font-size:0.82rem;max-width:600px;margin:0 auto 1.25rem">
          XRisk never fabricates LIME rules or surrogate weights. Fall back cleanly to Coefficient-Based or SHAP explanations.
        </p>
        <div style="display:flex;justify-content:center;gap:0.65rem;flex-wrap:wrap">
          <button type="button" class="xr-btn-royal" data-xai-method="coefficients">
            Fall Back to Coefficient-Based →
          </button>
          <button type="button" class="xr-btn-secondary" data-xai-method="shap">
            Inspect SHAP Values
          </button>
        </div>
      </section>
    `;
  }

  if (!isCustomSelected) {
    return `
      <section class="xr-xai-scope-card">
        <div class="xr-feature-card-title">
          <span>LIME Scope Notice: Computed Strictly for Primary Prediction Only</span>
          <span class="xr-xai-status-pill scope-muted">Holdout Row #${escapeHtml(selectedRecord?.row_index ?? selectedIdx)}</span>
        </div>
        <p style="color:#FFE4E6;font-size:0.88rem;line-height:1.5;margin:0.5rem 0 1rem">
          To preserve responsive prediction latency and avoid synthetic extrapolation, <strong>LimeTabularExplainer</strong> runs strictly on the <strong>Primary Prediction</strong> using pre-encoded domain perturbations through <code>TabularPreprocessor.transform()</code>. It is intentionally <strong>not</strong> run across holdout test rows.
        </p>
        ${renderInstanceSelectorBox(r, selectedIdx, predictions, primary, true)}
        <div style="display:flex;gap:0.65rem;flex-wrap:wrap">
          <button type="button" class="xr-btn-royal" data-focus-primary-instance="1">
            Switch to Primary Prediction to View LIME →
          </button>
          <button type="button" class="xr-btn-secondary" data-xai-method="shap">
            View Holdout Row #${escapeHtml(selectedRecord?.row_index ?? selectedIdx)} in SHAP
          </button>
        </div>
      </section>
    `;
  }

  const r2Val = limePrimary.local_fidelity_r2;
  let r2Quality = "Surrogate Fit";
  let r2Color = "#38BDF8";
  if (typeof r2Val === "number") {
    if (r2Val >= 0.85) {
      r2Quality = "High Local Fidelity";
      r2Color = "#34D399";
    } else if (r2Val >= 0.65) {
      r2Quality = "Moderate Local Fidelity";
      r2Color = "#F59E0B";
    } else {
      r2Quality = "Low Local Fidelity (Non-linear Boundary)";
      r2Color = "#FB7185";
    }
  }

  const posCls = limePrimary.positive_class || limeMeta.positive_class || r.metrics?.positive_class || null;
  const factors = limePrimary.top_factors || [];

  return `
    <div class="xr-xai-telemetry-grid">
      <div class="xr-xai-telemetry-box">
        <span class="xr-xai-telemetry-label">Local Fidelity R²</span>
        <div class="xr-xai-telemetry-val" style="color:${r2Color}">${r2Val != null ? Number(r2Val).toFixed(4) : "N/A"}</div>
        <span class="xr-xai-telemetry-sub">${escapeHtml(r2Quality)}</span>
      </div>
      <div class="xr-xai-telemetry-box">
        <span class="xr-xai-telemetry-label">Scope &amp; Domain</span>
        <div class="xr-xai-telemetry-val" style="font-size:0.9rem">Primary Prediction Only</div>
        <span class="xr-xai-telemetry-sub">Original pre-encoded features (${limePrimary.num_samples ?? limeMeta.num_samples ?? 600} samples)</span>
      </div>
      <div class="xr-xai-telemetry-box">
        <span class="xr-xai-telemetry-label">Surrogate Output Space</span>
        <div class="xr-xai-telemetry-val" style="font-size:0.9rem">${isCls ? `Prob('${escapeHtml(posCls || "positive")}')` : `Target (${escapeHtml(r.target_column)})`}</div>
        <span class="xr-xai-telemetry-sub">${isCls ? "Local probability perturbation" : "Direct regression target units"}</span>
      </div>
      <div class="xr-xai-telemetry-box">
        <span class="xr-xai-telemetry-label">Surrogate Pred / Intercept</span>
        <div class="xr-xai-telemetry-val">${limePrimary.local_prediction != null ? Number(limePrimary.local_prediction).toFixed(4) : "N/A"} / ${limePrimary.intercept != null ? Number(limePrimary.intercept).toFixed(4) : "N/A"}</div>
        <span class="xr-xai-telemetry-sub">Local weighted Ridge fit</span>
      </div>
    </div>

    <section class="xr-feature-card">
      <div class="xr-feature-card-title">
        <span>LIME Local Feature Weights &amp; Readable Decision Rules (Primary Prediction)</span>
        <span class="xr-xai-status-pill primary-only">Primary Instance Only</span>
      </div>
      <div class="xr-feature-card-subtitle">
        Local linear surrogate fitted over ${limePrimary.num_samples ?? 600} domain-valid neighborhood samples (categorical values sampled discretely from train vocabularies and transformed via <code>TabularPreprocessor</code>).
      </div>

      ${renderInstanceSelectorBox(r, selectedIdx, predictions, primary, true)}

      <div class="xr-diverging-chart-wrap">
        ${
          factors.length > 0
            ? renderDivergingAttributionSvgHtml(factors, {
                maxItems: 8,
                decimals: 4,
                zeroLabel: "0.0 Local Intercept",
                negativeLabel: `Decreases ${isCls ? `P(${posCls || "adverse"})` : "Target"}`,
                positiveLabel: `Increases ${isCls ? `P(${posCls || "adverse"})` : "Target"}`,
                ariaLabel: "LIME Ranked Feature Contribution Chart",
              })
            : ""
        }
        <div class="xr-diverging-legend-row">
          <span class="xr-diverging-legend-neg">← Decreases ${isCls ? `P(${escapeHtml(posCls || "adverse")})` : "Target"}</span>
          <span class="xr-diverging-legend-zero">[ 0.0 Local Intercept ]</span>
          <span class="xr-diverging-legend-pos">Increases ${isCls ? `P(${escapeHtml(posCls || "adverse")})` : "Target"} →</span>
        </div>
        ${renderDivergingFactorRows(
          factors,
          primary,
          "No LIME surrogate weights returned for the primary prediction.",
          4,
          true
        )}
      </div>

      <div class="xr-baseline-note-box">
        <strong>LIME Domain Integrity &amp; Scope Safeguard:</strong>
        Readable rules above (e.g., <code>feature=category</code> or numeric threshold intervals) reflect original pre-encoded units, never fractional one-hot perturbations. This local surrogate strictly approximates the <strong>Primary Prediction</strong> neighborhood; individual holdout rows retain exact SHAP and Coefficient-Based attributions instead.
      </div>
    </section>
  `;
}

function renderExplainabilityCard(r) {
  if (!r || !r.explanation) {
    return `
      <section class="xr-card">
        <div class="xr-empty-state">
          <h3 style="color:#FFF1F2;margin-top:0">Explanation Unavailable</h3>
          <p style="color:#B9A5AB;font-size:0.9rem">The model prediction results did not include an explainability payload.</p>
        </div>
      </section>
    `;
  }

  const explanation = r.explanation;
  const predictions = r.predictions || [];
  const primary = r.primary_prediction || null;

  const isCustomSelected = state.selectedInstanceIndex === -1 && Boolean(primary);
  const selectedIdx = isCustomSelected
    ? -1
    : Math.min(
        Math.max(0, state.selectedInstanceIndex ?? -1),
        Math.max(0, predictions.length - 1)
      );
  const selectedRecord = isCustomSelected
    ? primary
    : (predictions[selectedIdx] || primary || null);

  const statuses = getExplainabilityMethodStatuses(r, selectedRecord, isCustomSelected);
  const activeMethod = state.activeXaiMethod || (statuses.shap.available ? "shap" : "coefficients");

  let methodContentHtml = "";
  if (activeMethod === "shap") {
    methodContentHtml = renderShapExplainabilitySection(r, selectedRecord, selectedIdx, predictions, primary);
  } else if (activeMethod === "lime") {
    methodContentHtml = renderLimeExplainabilitySection(r, selectedRecord, selectedIdx, predictions, primary, isCustomSelected);
  } else {
    methodContentHtml = `
      <!-- Screen 5: Coefficient-Based Two-Column Explainability Grid -->
      <section class="xr-explain-proto-grid">
        ${renderGlobalFeatureImportanceCard(explanation, r)}
        ${renderLocalAttributionCard(r, selectedRecord, selectedIdx, predictions, primary)}
      </section>

      <!-- Executive Explanation Summary & Governance -->
      ${renderExplanationSummaryCard(explanation, selectedRecord)}
    `;
  }

  return `
    ${renderPredictionOverviewCard(r, selectedRecord)}
    ${renderExplainabilityMethodSelector(r, statuses, activeMethod)}
    ${methodContentHtml}
  `;
}


function renderPredictionsTableCard(task_type, predictions) {
  if (!predictions || predictions.length === 0) return "";
  const isClassification = task_type === "classification";

  const predictionRows = predictions
    .map((item) => {
      const matched =
        isClassification &&
        String(item.predicted_class) === String(item.actual_class);
      const probOrResidual =
        isClassification && item.probabilities
          ? `<div class="xr-prob-chips">${Object.entries(item.probabilities)
              .map(
                ([cls, prob]) =>
                  `<span class="xr-chip">${escapeHtml(cls)}: ${(
                    Number(prob) * 100
                  ).toFixed(1)}%</span>`
              )
              .join("")}</div>`
          : `<code>${escapeHtml(
              isInrMonetaryUnit(item?.risk_assessment?.units)
                ? formatInrCurrency(item.residual)
                : formatExactNumericalPrediction(item.residual)
            )}</code>`;

      const factorsHtml = (item.top_factors || [])
        .slice(0, 3)
        .map((f) => {
          const cls =
            f.contribution > 0
              ? "xr-factor-pos"
              : f.contribution < 0
              ? "xr-factor-neg"
              : "";
          const sign = f.contribution > 0 ? "+" : "";
          return `<span class="xr-factor-badge ${cls}">${escapeHtml(
            f.feature
          )}: ${sign}${f.contribution}</span>`;
        })
        .join("");

      return `
        <tr>
          <td><code>#${escapeHtml(item.row_index)}</code></td>
          <td>${renderRiskBadge(item.risk_assessment, false)}</td>
          <td><strong class="xr-pred-highlight">${escapeHtml(
            isClassification
              ? item.predicted_class
              : isInrMonetaryUnit(item?.risk_assessment?.units)
              ? formatInrCurrency(item.predicted_value)
              : formatExactNumericalPrediction(item.predicted_value)
          )}</strong></td>
          <td>${
            isClassification
              ? `<span class="xr-match-tag ${
                  matched ? "xr-match-ok" : "xr-match-diff"
                }">${escapeHtml(item.actual_class)} ${
                  matched ? "✓" : "≠"
                }</span>`
              : escapeHtml(
                  isInrMonetaryUnit(item?.risk_assessment?.units)
                    ? formatInrCurrency(item.actual_value)
                    : formatExactNumericalPrediction(item.actual_value)
                )
          }</td>
          <td>${probOrResidual}</td>
          <td><div class="xr-factors-list">${factorsHtml}</div></td>
        </tr>
      `;
    })
    .join("");

  return `
    <section class="xr-card">
      <div class="xr-card-header">
        <div>
          <h2 class="xr-card-title">Holdout Test-Set Record Predictions, 4-Color Risk Tiers &amp; Local Drivers</h2>
          <p class="xr-card-desc">
            Showing ${predictions.length} held-out test records evaluated after training. Class probabilities represent model estimates rather than proven certainty.
          </p>
        </div>
      </div>

      <div class="xr-table-wrap">
        <table class="xr-table">
          <thead>
            <tr>
              <th>Dataset Row #</th>
              <th>Semantic Risk Level</th>
              <th>${isClassification ? "Predicted Class" : "Predicted Value"}</th>
              <th>${isClassification ? "Actual Class" : "Actual Value"}</th>
              <th>${
                isClassification
                  ? "Estimated Class Probabilities"
                  : "Residual (Actual − Pred)"
              }</th>
              <th>Top Local Feature Contributions</th>
            </tr>
          </thead>
          <tbody>${predictionRows}</tbody>
        </table>
      </div>
    </section>
  `;
}

function renderExplainabilityView() {
  if (state.isSubmitting || state.historyLoading) {
    const selectedOpt =
      getModelsForTask(resolveEffectiveTaskType()).find(
        (m) => m.id === state.selectedModelType
      ) || null;
    const isTreeSelected = selectedOpt?.family === "tree";
    return `
      ${renderAssistantHUD(state)}
      <section class="xr-xai-state-card">
        <div class="xr-spinner" style="margin:0 auto 0.85rem"></div>
        <h3 style="color:#FFF1F2;margin:0 0 0.4rem">Computing Model Explainability Suite</h3>
        <p style="font-size:0.88rem;color:#B9A5AB;max-width:520px;margin:0 auto">
          ${
            isTreeSelected
              ? "Generating tree ensemble impurity importances, SHAP TreeExplainer values, and primary-instance LIME surrogate attributions..."
              : "Generating standardized coefficient weights, analytical SHAP LinearExplainer values, and primary-instance LIME surrogate attributions..."
          }
        </p>
      </section>
    `;
  }

  const inlineErrorHtml = state.uiError
    ? `
      <div class="xr-xai-state-card error" style="margin-bottom:1.25rem;text-align:left">
        <h3 style="color:#FB7185;margin:0 0 0.35rem">${escapeHtml(state.uiError.title || "Explainability Error")}</h3>
        <p style="color:#FFE4E6;font-size:0.86rem;margin:0">${escapeHtml(state.uiError.message || "Unable to load explainability results.")}</p>
      </div>
    `
    : "";

  if (!state.result) {
    return `
      ${renderAssistantHUD(state)}
      ${inlineErrorHtml}
      <section class="xr-card">
        <div class="xr-empty-state">
          <h3 style="color:var(--xr-text-navy);margin-top:0">No Active Prediction Loaded for Explanation</h3>
          <p style="font-size:0.9rem;color:var(--xr-text-secondary);max-width:540px;margin:0 auto 1.25rem">
            Run a prediction in the <strong>Predict Risk</strong> 3-step wizard or restore a saved record from History to inspect Coefficient-Based, SHAP, and LIME attribution studios.
          </p>
          <button type="button" class="xr-btn-royal" data-nav-view="workspace">
            Launch Predict Risk Wizard →
          </button>
        </div>
      </section>
    `;
  }

  return `
    <div class="xr-results-stack">
      ${renderAssistantHUD(state)}
      ${inlineErrorHtml}
      <div class="xr-card" style="padding:1rem 1.5rem;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.75rem">
        <div style="display:flex;align-items:center;gap:0.6rem;flex-wrap:wrap">
          <span class="xr-sector-tag">${escapeHtml(state.result.dataset_source?.sector || "Healthcare")}</span>
          <strong>Target:</strong> <code>${escapeHtml(state.result.target_column)}</code> |
          <strong>Model:</strong> <code>${escapeHtml(state.result.model?.name || "Baseline")}</code>
          ${renderRiskBadge(state.result.primary_prediction?.risk_assessment, false)}
        </div>
        <div style="display:flex;gap:0.5rem">
          <button type="button" class="xr-btn-secondary xr-btn-sm" data-nav-view="insights">
            Holdout Diagnostics &amp; EDA →
          </button>
          <button type="button" class="xr-btn-royal xr-btn-sm" data-nav-view="workspace">
            ← Return to Prediction Wizard
          </button>
        </div>
      </div>

      ${renderExplainabilityCard(state.result)}
    </div>
  `;
}


function renderInsightsView() {
  if (!state.result) {
    return `
      <section class="xr-card">
        <div class="xr-empty-state">
          <h3>No Active Evaluation Metrics or Visualizations Loaded</h3>
          <p>
            Execute a model run in <strong>Predict Risk</strong> or launch a benchmark from the <strong>12-Sector Dataset Library</strong> to view 4-level risk distributions, ROC &amp; PR curves, calibration plots, confusion matrices, regression scatter plots, and dataset EDA.
          </p>
          <div style="display: flex; justify-content: center; gap: 0.75rem; margin-top: 1rem">
            <button type="button" class="xr-btn-royal" data-nav-view="workspace">
              Go to Predict Risk Wizard
            </button>
            <button type="button" class="xr-btn-secondary" data-nav-view="library">
              Open 12-Sector Library
            </button>
          </div>
        </div>
      </section>
    `;
  }

  return `
    <div class="xr-eval-container xr-results-stack">
      <div class="xr-eval-header-bar">
        <div style="display:flex;align-items:center;gap:0.65rem;flex-wrap:wrap">
          <span class="xr-sector-tag">${escapeHtml(
            state.result.dataset_source?.sector || "Other / Custom"
          )}</span>
          <strong style="color:#FFF1F2">Target:</strong> <code>${escapeHtml(
            state.result.target_column
          )}</code> |
          <strong style="color:#FFF1F2">Model:</strong> <code>${escapeHtml(
            (state.result.model?.selected_model || state.result.model?.name || "").replace(/_/g, " ")
          )}</code>
          ${renderRiskBadge(
            state.result.primary_prediction?.risk_assessment,
            false
          )}
        </div>
        <div style="display:flex;gap:0.5rem">
          <button type="button" class="xr-btn-royal xr-btn-sm" data-nav-view="explainability">
            Open Explainability Studio →
          </button>
          <button type="button" class="xr-btn-secondary xr-btn-sm" data-nav-view="workspace">
            ← Return to Prediction Wizard
          </button>
        </div>
      </div>

      ${renderResultsSummaryCard(state.result)}
      ${renderClassificationCurvesCard(state.result)}
      ${renderConfusionOrResidualCard(state.result)}
      ${renderRiskDistributionCard(state.result)}

      <!-- Methodological Governance & Scientific Safeguards -->
      <section class="xr-eval-governance-box">
        <div class="xr-eval-gov-icon">⚖</div>
        <div class="xr-eval-gov-body">
          <div class="xr-eval-gov-title">
            Methodological Governance &amp; Holdout Diagnostic Disclosures
          </div>
          <p class="xr-eval-gov-text">
            <strong>1. Generalization Scope:</strong> All metrics displayed above reflect out-of-sample performance on the ${state.result.dataset_summary?.test_rows || 0} held-out test records partitioned prior to model fitting. Preprocessing transformations (imputation medians, standard scalers, categorical encodings) were strictly trained on the training split to avoid data leakage.
            <br />
            <strong>2. Future Guarantee Limitation:</strong> While empirical holdout error establishes baseline model calibration, it does not constitute an infallible guarantee of operational accuracy under real-world data drift or distribution shift.
            <br />
            <strong>3. Methodological Transparency:</strong> ${
              state.result.model?.family === "tree" ||
              isTreeExplainabilityPayload(state.result.explanation, state.result)
                ? "This run uses a deterministic Scikit-Learn tree ensemble (Random Forest or Gradient Boosting) paired with TreeSHAP and primary-instance LIME local surrogate attribution; global impurity scores indicate feature magnitude rather than monotonic linear sign."
                : "This run uses a Scikit-Learn L2-regularized linear baseline (Logistic Regression for classification; Ridge Regression for regression) paired with SHAP LinearExplainer and primary-instance LIME local surrogate attribution."
            }
          </p>
        </div>
      </section>

      ${renderDatasetExplorationCard(state.result)}
      ${renderPredictionsTableCard(
        state.result.task_type,
        state.result.predictions
      )}
    </div>
  `;
}


function renderHistoryView() {
  const isServer = state.historySource === "server";
  const items = state.serverHistory || [];
  const currentSector = state.historySectorFilter || "All";

  return `
    <section class="xr-history-card">
      <div class="xr-card-header" style="margin-bottom:1.25rem">
        <div>
          <h2 class="xr-card-title">Prediction History &amp; Model Audit</h2>
          <p class="xr-card-desc">
            Synchronized prediction runs backed by MongoDB persistence with resilient offline fallback.
          </p>
        </div>
      </div>

      <!-- User-Scoped Authenticated History Disclosure Banner -->
      <div class="xr-history-notice-banner">
        <span class="xr-history-notice-icon">🔒</span>
        <div>
          <strong>User-Scoped Authenticated Prediction History:</strong> Only prediction runs belonging to your authenticated session are shown below. Prediction inputs are persisted per user in MongoDB and never cached in browser localStorage.
        </div>
      </div>

      <!-- History Toolbar -->
      <div class="xr-history-toolbar">
        <div style="display:flex;align-items:center;gap:0.75rem;flex-wrap:wrap">
          <span class="xr-history-status-badge ${isServer ? "xr-badge-server" : "xr-badge-offline"}">
            ${isServer ? "● MongoDB Synchronized" : "▲ Local Offline Fallback"}
          </span>
          <span style="font-size:0.82rem;color:var(--xr-muted)">
            Total Records: <strong style="color:var(--xr-text-main)">${state.historyTotalCount}</strong>
          </span>
        </div>

        <div class="xr-history-controls">
          <label style="font-size:0.8rem;color:var(--xr-muted);display:flex;align-items:center;gap:0.4rem">
            <span>Sector:</span>
            <select id="xr-history-sector-select" class="xr-select" style="padding:0.3rem 0.6rem;font-size:0.8rem;background:#2B1921;border:1px solid #48232F;color:#FFF1F2;border-radius:6px">
              <option value="All" ${currentSector === "All" ? "selected" : ""}>All Sectors</option>
              ${ALL_12_SECTORS.map((s) => `<option value="${escapeHtml(s)}" ${currentSector === s ? "selected" : ""}>${escapeHtml(s)}</option>`).join("")}
            </select>
          </label>

          <button id="xr-refresh-history-btn" type="button" class="xr-btn-secondary xr-btn-sm" title="Refresh history from server">
            ↻ Refresh
          </button>

          ${
            state.historyTotalCount > 0
              ? `<button id="xr-clear-history-btn" type="button" class="xr-btn-secondary xr-btn-sm" style="color:#FB7185;border-color:rgba(225,29,72,0.4)" title="Clear prediction history">
                  🗑 Clear History
                 </button>`
              : ""
          }
        </div>
      </div>

      <!-- Content Area -->
      ${
        state.historyLoading
          ? `
          <div class="xr-loading-state" style="padding:3.5rem 1rem;text-align:center">
            <div class="xr-spinner" style="margin:0 auto 1rem auto"></div>
            <p style="color:#B9A5AB;font-size:0.9rem">Fetching prediction history from database...</p>
          </div>
        `
          : items.length === 0
          ? `
          <div class="xr-empty-state" style="padding:3rem 1.5rem;text-align:center">
            <h3 style="color:#FFF1F2;margin-top:0">No Prediction Records Found</h3>
            <p style="font-size:0.9rem;color:#B9A5AB;margin-bottom:1.25rem;max-width:500px;margin-left:auto;margin-right:auto">
              ${
                currentSector !== "All"
                  ? `No prediction runs found for sector "${escapeHtml(currentSector)}". Select another sector or execute a prediction in the wizard.`
                  : "Execute an explainable risk prediction in the 3-step wizard to record real predictions in MongoDB."
              }
            </p>
            <button type="button" class="xr-btn-royal" data-nav-view="workspace">
              Predict Risk Now →
            </button>
          </div>
        `
          : `
          <div class="xr-table-wrap">
            <table class="xr-table">
              <thead>
                <tr>
                  <th style="width:40px">#</th>
                  <th>Date &amp; Time</th>
                  <th>Sector</th>
                  <th>Dataset / Target</th>
                  <th>Task &amp; Model</th>
                  <th>Prediction / Risk</th>
                  <th>Storage</th>
                  <th style="text-align:right">Actions</th>
                </tr>
              </thead>
              <tbody>
                ${items
                  .map((item, idx) => {
                    const row = formatHistoryRow(item, idx);
                    return `
                      <tr key="${escapeHtml(row.id)}">
                        <td><strong>${idx + 1 + (state.historyPage - 1) * state.historyLimit}</strong></td>
                        <td style="white-space:nowrap;font-size:0.76rem;color:#B9A5AB">${escapeHtml(row.dateStr)}</td>
                        <td><span class="xr-sector-tag">${escapeHtml(row.sector)}</span></td>
                        <td style="min-width:130px">
                          <div style="font-weight:600;color:#FFF1F2">${escapeHtml(row.datasetName)}</div>
                          <div style="font-size:0.73rem;color:#B9A5AB;font-family:monospace;overflow-wrap:anywhere">target: ${escapeHtml(row.targetCol)}</div>
                        </td>
                        <td>
                          <span class="xr-task-tag ${row.taskType === "classification" ? "xr-task-cls" : "xr-task-reg"}">
                            ${row.taskType}
                          </span>
                          <div class="xr-history-model-name">${escapeHtml(row.modelName)}</div>
                        </td>
                        <td>
                          <div style="display:flex;align-items:center;gap:0.35rem;flex-wrap:wrap">
                            ${renderRiskBadge(row.riskAssessment, false)}
                            ${row.predictedValStr ? `<span style="font-size:0.76rem;font-weight:600;color:#FFF1F2">${escapeHtml(row.predictedValStr)}</span>` : ""}
                          </div>
                          <div style="font-size:0.73rem;color:#FB7185;margin-top:2px">${escapeHtml(row.confidenceStr)}</div>
                        </td>
                        <td>
                          <span class="xr-persisted-pill ${row.isPersisted ? "xr-persisted-server" : "xr-persisted-local"}">
                            ${row.isPersisted ? "☁ MongoDB" : "⚡ Local"}
                          </span>
                        </td>
                        <td style="text-align:right;white-space:nowrap">
                          <div class="xr-history-actions">
                            <button
                              type="button"
                              class="xr-btn-royal xr-btn-sm"
                              data-restore-history-id="${escapeHtml(row.id)}"
                              title="Restore prediction into Explainability Studio"
                            >
                              Restore to Studio
                            </button>
                            <button
                              type="button"
                              class="xr-btn-secondary xr-btn-sm"
                              data-delete-history-id="${escapeHtml(row.id)}"
                              title="Delete this record"
                              aria-label="Delete this record"
                              style="color:#FB7185;border-color:rgba(225,29,72,0.3)"
                            >
                              🗑
                            </button>
                          </div>
                        </td>
                      </tr>
                    `;
                  })
                  .join("")}
              </tbody>
            </table>
          </div>

          <!-- Pagination Controls -->
          <div class="xr-pagination-wrap">
            <div>
              Showing page <strong style="color:#FFF1F2">${state.historyPage}</strong> of <strong style="color:#FFF1F2">${state.historyTotalPages}</strong>
              (${state.historyTotalCount} total records)
            </div>
            <div class="xr-pagination-buttons">
              <button
                id="xr-history-prev-btn"
                type="button"
                class="xr-btn-secondary xr-btn-sm"
                ${state.historyPage <= 1 ? "disabled" : ""}
                style="${state.historyPage <= 1 ? "opacity:0.5;cursor:not-allowed" : ""}"
              >
                ← Previous
              </button>
              <button
                id="xr-history-next-btn"
                type="button"
                class="xr-btn-secondary xr-btn-sm"
                ${state.historyPage >= state.historyTotalPages ? "disabled" : ""}
                style="${state.historyPage >= state.historyTotalPages ? "opacity:0.5;cursor:not-allowed" : ""}"
              >
                Next →
              </button>
            </div>
          </div>
        `
      }
    </section>
  `;
}


function renderBenchmarkComparisonChart(bench) {
  if (!bench || !Array.isArray(bench.candidates) || bench.candidates.length === 0) {
    return "";
  }
  const isCls = bench.task_type === "classification";
  const metricDefs = isCls
    ? [
        { key: "cv_f1_macro", label: "CV F1 Macro", lowerBetter: false, source: "cv", metric: "f1_macro" },
        { key: "cv_accuracy", label: "CV Accuracy", lowerBetter: false, source: "cv", metric: "accuracy" },
        { key: "cv_roc_auc", label: "CV ROC-AUC", lowerBetter: false, source: "cv", metric: "roc_auc" },
        { key: "cv_pr_auc", label: "CV PR-AUC", lowerBetter: false, source: "cv", metric: "pr_auc" },
        { key: "cv_brier_score", label: "CV Brier Score (↓)", lowerBetter: true, source: "cv", metric: "brier_score" },
        { key: "cv_ece", label: "CV ECE (↓)", lowerBetter: true, source: "cv", metric: "ece" },
        { key: "ho_f1_macro", label: "Holdout F1 Macro", lowerBetter: false, source: "holdout", metric: "f1_macro" },
        { key: "ho_train_ms", label: "Train Latency ms (↓)", lowerBetter: true, source: "latency", metric: "holdout_train_time_ms" },
      ]
    : [
        { key: "cv_r2", label: "CV R²", lowerBetter: false, source: "cv", metric: "r2" },
        { key: "cv_rmse", label: "CV RMSE (↓)", lowerBetter: true, source: "cv", metric: "rmse" },
        { key: "cv_mae", label: "CV MAE (↓)", lowerBetter: true, source: "cv", metric: "mae" },
        { key: "ho_r2", label: "Holdout R²", lowerBetter: false, source: "holdout", metric: "r2" },
        { key: "ho_train_ms", label: "Train Latency ms (↓)", lowerBetter: true, source: "latency", metric: "holdout_train_time_ms" },
      ];

  const defaultKey = metricDefs[0].key;
  const activeDef =
    metricDefs.find((m) => m.key === state.benchmarkMetricKey) || metricDefs[0];
  if (state.benchmarkMetricKey !== activeDef.key) {
    state.benchmarkMetricKey = activeDef.key;
  }

  const rows = bench.candidates.map((cand) => {
    const isOk = cand.status === "ok" || cand.status === "partial_timeout_guardrail";
    let val = null;
    let std = null;
    if (isOk) {
      if (activeDef.source === "cv") {
        const entry = cand.cv_metrics?.[activeDef.metric];
        if (entry && entry.mean != null && Number.isFinite(Number(entry.mean))) {
          val = Number(entry.mean);
          std = entry.std != null && Number.isFinite(Number(entry.std)) ? Number(entry.std) : null;
        }
      } else if (activeDef.source === "holdout") {
        const raw = cand.holdout_metrics?.[activeDef.metric];
        if (raw != null && Number.isFinite(Number(raw))) val = Number(raw);
      } else if (activeDef.source === "latency") {
        const raw = cand[activeDef.metric];
        if (raw != null && Number.isFinite(Number(raw))) val = Number(raw);
      }
    }
    return { cand, isOk, val, std };
  });

  const validVals = rows.filter((r) => r.val !== null).map((r) => r.val);
  const maxVal = validVals.length ? Math.max(...validVals.map((v) => Math.max(v, 0)), 0.0001) : 1;
  const bestVal = validVals.length
    ? activeDef.lowerBetter
      ? Math.min(...validVals)
      : Math.max(...validVals)
    : null;

  const tabsHtml = metricDefs
    .map(
      (def) => `
      <button
        type="button"
        class="xr-bench-metric-tab ${def.key === activeDef.key ? "active" : ""}"
        data-bench-metric="${escapeHtml(def.key)}"
      >
        ${escapeHtml(def.label)}
      </button>
    `
    )
    .join("");

  const barsHtml = rows
    .map(({ cand, isOk, val, std }) => {
      const label = formatModelDisplayName(cand.model_name || cand.model_type);
      const isWinner = val !== null && bestVal !== null && Math.abs(val - bestVal) < 1e-9;
      let widthPct = 0;
      if (val !== null) {
        if (activeDef.lowerBetter) {
          widthPct = maxVal > 0 ? Math.max(8, Math.min(100, (val / maxVal) * 100)) : 8;
        } else {
          widthPct = Math.max(4, Math.min(100, (Math.max(val, 0) / maxVal) * 100));
        }
      }
      const valText =
        val === null
          ? isOk
            ? "N/A"
            : cand.status || "failed"
          : activeDef.source === "latency"
          ? `${val.toFixed(2)} ms`
          : std !== null
          ? `${val.toFixed(4)} ± ${std.toFixed(4)}`
          : val.toFixed(4);
      const isLinear = cand.model_family === "linear";

      return `
        <div class="xr-bench-bar-row">
          <div style="display:flex;align-items:center;gap:0.4rem;flex-wrap:wrap">
            <strong style="color:#FFF1F2;font-size:0.84rem">${escapeHtml(label)}</strong>
            ${
              isWinner
                ? `<span class="xr-bench-status-pill xr-bench-status-ok">${activeDef.lowerBetter ? "Fastest / Lowest" : "Top Score"}</span>`
                : ""
            }
          </div>
          <div class="xr-bench-bar-track" role="progressbar" aria-label="${escapeHtml(label)} ${escapeHtml(activeDef.label)}" aria-valuenow="${Math.round(widthPct)}" aria-valuemin="0" aria-valuemax="100">
            <div class="xr-bench-bar-fill ${isLinear ? "linear" : ""}" style="width:${widthPct.toFixed(1)}%"></div>
          </div>
          <div style="text-align:right;font-family:monospace;font-size:0.82rem;color:#FFF1F2">
            ${escapeHtml(valText)}
          </div>
        </div>
      `;
    })
    .join("");

  const svgChartHtml = renderBenchmarkComparisonSvgHtml(
    rows.map((row) => ({
      ...row,
      displayName: formatModelDisplayName(row.cand.model_name || row.cand.model_type),
    })),
    activeDef
  );

  return `
    <div class="xr-bench-chart-card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.75rem">
        <div>
          <strong style="color:#FFF1F2;font-size:0.95rem">Interactive Model Comparison Chart — ${escapeHtml(activeDef.label)}</strong>
          <div style="font-size:0.76rem;color:#B9A5AB;margin-top:2px">
            Blue bars represent linear baseline estimators; Crimson bars represent bounded tree ensembles. ${
              activeDef.lowerBetter ? "Lower values indicate better performance or lower latency." : "Higher values indicate stronger empirical performance."
            }
          </div>
        </div>
      </div>
      <div class="xr-bench-metric-tabs" role="tablist" aria-label="Benchmark metric selector">
        ${tabsHtml}
      </div>
      ${svgChartHtml}
      <div style="margin-top:0.85rem">${barsHtml}</div>
    </div>
  `;
}

function getSelectedBenchmarkContext() {
  const workspaceReady = Boolean(
    state.csvMeta &&
      ((state.sourceMode === "upload" && state.file) ||
        (state.sourceMode === "url" && state.csvUrl.trim()) ||
        (state.sourceMode === "library" && state.selectedLibraryDataset))
  );
  const chosenId =
    state.benchmarkSelectedDatasetId ||
    (workspaceReady ? "__workspace__" : state.libraryDatasets[0]?.id || "");

  if (chosenId === "__workspace__" && workspaceReady) {
    const isSynth = state.sourceMode === "library" && state.selectedLibraryDataset;
    return {
      selectValue: "__workspace__",
      isReady: true,
      isSynthetic: Boolean(isSynth),
      label: `${state.csvMeta.filename || state.selectedLibraryDataset?.name || "Active Workspace Dataset"}`,
      sector: state.selectedSectorForUpload || state.selectedLibraryDataset?.sector || "Other / Custom",
      targetColumn: state.targetColumn,
      taskType: state.taskType || "auto",
      file: state.sourceMode === "upload" ? state.file : null,
      csvUrl: state.sourceMode === "url" ? state.csvUrl.trim() : null,
      datasetId: state.sourceMode === "library" ? state.selectedLibraryDataset?.id : null,
      libraryDataset: state.selectedLibraryDataset || null,
    };
  }

  const ds =
    state.libraryDatasets.find((d) => d.id === chosenId) ||
    state.libraryDatasets[0] ||
    null;
  if (ds) {
    return {
      selectValue: ds.id,
      isReady: true,
      isSynthetic: true,
      label: ds.name,
      sector: ds.sector,
      targetColumn: ds.target_column,
      taskType: ds.task_type || "auto",
      file: null,
      csvUrl: null,
      datasetId: ds.id,
      libraryDataset: ds,
    };
  }

  return {
    selectValue: "",
    isReady: false,
    isSynthetic: false,
    label: "No Dataset Loaded",
    sector: state.selectedSectorForUpload || "Healthcare",
    targetColumn: "",
    taskType: "auto",
    file: null,
    csvUrl: null,
    datasetId: null,
    libraryDataset: null,
  };
}

function renderBenchmarkView() {
  const ctx = getSelectedBenchmarkContext();
  const workspaceReady = Boolean(
    state.csvMeta &&
      ((state.sourceMode === "upload" && state.file) ||
        (state.sourceMode === "url" && state.csvUrl.trim()) ||
        (state.sourceMode === "library" && state.selectedLibraryDataset))
  );

  const optionsHtml = [
    workspaceReady
      ? `<option value="__workspace__" ${
          ctx.selectValue === "__workspace__" ? "selected" : ""
        }>Active Workspace: ${escapeHtml(
          state.csvMeta.filename || "Uploaded CSV"
        )} [${state.sourceMode === "library" ? "Built-in Synthetic Demo" : "User / URL Real Data"}] — target: ${escapeHtml(
          state.targetColumn || "?"
        )}</option>`
      : "",
    state.libraryDatasets.length > 0
      ? `<optgroup label="Built-in Synthetic Demo Sector Datasets (12 Sectors)">${state.libraryDatasets
          .map(
            (ds) =>
              `<option value="${escapeHtml(ds.id)}" ${
                ctx.selectValue === ds.id ? "selected" : ""
              }>${escapeHtml(ds.sector)} — ${escapeHtml(ds.name)} (${escapeHtml(
                ds.task_type
              )} | Synthetic Demo)</option>`
          )
          .join("")}</optgroup>`
      : "",
  ].join("");

  const bench = state.benchmarkResult;
  let bodyHtml = "";

  if (state.isBenchmarking) {
    bodyHtml = `
      <div class="xr-xai-state-card" role="status" aria-live="polite">
        <div class="xr-spinner" style="margin:0 auto 0.85rem"></div>
        <h3 style="color:#FFF1F2;margin:0 0 0.4rem">Running Fair Multi-Model Benchmark...</h3>
        <p style="color:#B9A5AB;font-size:0.88rem;max-width:560px;margin:0 auto">
          Freezing identical holdout split &amp; CV folds, fitting <code>TabularPreprocessor</code> strictly inside each training fold (zero leakage), and benchmarking Linear Baseline + Random Forest + Gradient Boosting candidates.
        </p>
      </div>
    `;
  } else if (state.benchmarkError) {
    bodyHtml = `
      <div class="xr-xai-state-card error" role="alert" style="text-align:left">
        <h3 style="color:#FB7185;margin:0 0 0.35rem">${escapeHtml(state.benchmarkError.title || "Benchmark Execution Failed")}</h3>
        <p style="color:#FFE4E6;font-size:0.86rem;margin:0 0 0.75rem">${escapeHtml(state.benchmarkError.message || "Unable to complete benchmark.")}</p>
        ${
          state.benchmarkError.details
            ? `<pre class="xr-error-details">${escapeHtml(JSON.stringify(state.benchmarkError.details, null, 2))}</pre>`
            : ""
        }
      </div>
    `;
  } else if (!bench) {
    bodyHtml = `
      <div class="xr-xai-state-card">
        <h3 style="color:#FFF1F2;margin:0 0 0.4rem">Ready to Benchmark Candidate Models</h3>
        <p style="color:#B9A5AB;font-size:0.88rem;max-width:580px;margin:0 auto 1rem">
          Select a workspace dataset or any built-in sector benchmark above and click <strong>Run Fair Model Benchmark</strong> to compare all 3 candidate models for the detected task on identical frozen train/test and K-Fold CV splits.
        </p>
        <div style="display:flex;justify-content:center;gap:0.5rem;flex-wrap:wrap">
          <span class="xr-model-pill">Classification: L2 Logistic • Random Forest • Gradient Boosting</span>
          <span class="xr-model-pill">Regression: Ridge • Random Forest • Gradient Boosting</span>
        </div>
      </div>
    `;
  } else {
    const isCls = bench.task_type === "classification";
    const dsSummary = bench.dataset_summary || {};
    const vCfg = bench.validation_config || {};
    const isSyntheticSource = Boolean(
      bench.dataset_source?.is_synthetic ||
        bench.dataset_source?.source_type === "builtin_library"
    );
    const smallSampleWarn = Boolean(vCfg.small_sample_cv_warning);
    const candidates = bench.candidates || [];

    const fmtCvCell = (cand, key) => {
      const m = cand.cv_metrics?.[key];
      if (!m || m.mean == null) return `<span style="color:#6B7280">—</span>`;
      const stdStr = m.std != null ? ` ± ${Number(m.std).toFixed(4)}` : "";
      return `<strong>${Number(m.mean).toFixed(4)}</strong><span style="color:#B9A5AB;font-size:0.74rem">${stdStr}</span>`;
    };

    const fmtHoMetric = (cand, key, pct = false) => {
      const v = cand.holdout_metrics?.[key];
      if (v == null || !Number.isFinite(Number(v))) return "—";
      return pct ? `${(Number(v) * 100).toFixed(1)}%` : Number(v).toFixed(4);
    };

    const bestEntries = Object.entries(bench.comparison_summary?.best_by_metric || {});

    bodyHtml = `
      <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.65rem;margin-bottom:1rem">
        <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap">
          <span class="xr-task-tag ${isCls ? "xr-task-cls" : "xr-task-reg"}">${escapeHtml(bench.task_type)}</span>
          <span class="xr-bench-status-pill ${isSyntheticSource ? "xr-bench-status-skipped" : "xr-bench-status-ok"}">
            ${isSyntheticSource ? "Built-in Synthetic Demo Data" : "Real / User-Supplied Dataset"}
          </span>
          <span style="font-size:0.82rem;color:#B9A5AB">
            Target: <code style="color:#FFF1F2">${escapeHtml(bench.target_column)}</code>
            ${isCls && bench.positive_class ? `| Positive Class: <code style="color:#FB7185">${escapeHtml(bench.positive_class)}</code>` : ""}
          </span>
        </div>
        <span style="font-size:0.78rem;color:#B9A5AB">
          Benchmark ID: <code>${escapeHtml(bench.benchmark_id || "ephemeral")}</code> • Total time: <strong>${Number(bench.total_benchmark_time_ms || 0).toFixed(1)} ms</strong>
        </span>
      </div>

      ${
        smallSampleWarn
          ? `<div class="xr-alert xr-alert-warn" role="alert" style="margin-bottom:1.15rem">
              <div>
                <strong>Small-Dataset Reliability Warning:</strong> ${escapeHtml(
                  vCfg.cv_reliability_note ||
                    "Sample count is small; cross-validation variance may be elevated."
                )}
                ${
                  vCfg.cv_cap_reason
                    ? `<div style="font-size:0.78rem;margin-top:0.25rem;opacity:0.9">${escapeHtml(vCfg.cv_cap_reason)}</div>`
                    : ""
                }
              </div>
             </div>`
          : ""
      }

      <div class="xr-bench-meta-strip">
        <div class="xr-bench-meta-box">
          <span class="xr-bench-meta-label">Valid Rows (Split)</span>
          <span class="xr-bench-meta-val">${dsSummary.total_valid_rows ?? "—"} (${dsSummary.holdout_train_rows ?? 0} train / ${dsSummary.holdout_test_rows ?? 0} test)</span>
        </div>
        <div class="xr-bench-meta-box">
          <span class="xr-bench-meta-label">Feature Dimensionality</span>
          <span class="xr-bench-meta-val">${dsSummary.raw_feature_count ?? "—"} raw → ${dsSummary.encoded_feature_count ?? "—"} encoded</span>
        </div>
        <div class="xr-bench-meta-box">
          <span class="xr-bench-meta-label">Validation Protocol</span>
          <span class="xr-bench-meta-val">${escapeHtml(vCfg.cv_strategy || "KFold")} (${vCfg.effective_cv_folds ?? 0} folds, seed ${vCfg.random_seed ?? 42})</span>
        </div>
        <div class="xr-bench-meta-box">
          <span class="xr-bench-meta-label">Leakage Guard &amp; Split ID</span>
          <span class="xr-bench-meta-val">Train-fold only • #${escapeHtml(vCfg.split_fingerprint || "n/a")}</span>
        </div>
      </div>

      ${
        bestEntries.length > 0
          ? `<div style="display:flex;flex-wrap:wrap;gap:0.5rem;margin-bottom:1.15rem">
              ${bestEntries
                .map(
                  ([metricName, info]) => `
                  <span class="xr-model-pill">
                    Best ${escapeHtml(metricName.toUpperCase())}: <strong>${escapeHtml(
                      formatModelDisplayName(info.model_name || info.model_type)
                    )}</strong> (${Number(info.value).toFixed(4)} via ${escapeHtml(info.source || "cv")})
                  </span>
                `
                )
                .join("")}
            </div>`
          : ""
      }

      ${renderBenchmarkComparisonChart(bench)}

      <div class="xr-table-wrap">
        <table class="xr-table xr-bench-table">
          <thead>
            ${
              isCls
                ? `<tr>
                    <th>Candidate Model</th>
                    <th>Status</th>
                    <th>CV Accuracy</th>
                    <th>CV F1 Macro</th>
                    <th>CV ROC-AUC</th>
                    <th>CV Brier (↓)</th>
                    <th>Holdout Metrics</th>
                    <th>Latency</th>
                    <th>Action</th>
                  </tr>`
                : `<tr>
                    <th>Candidate Model</th>
                    <th>Status</th>
                    <th>CV R²</th>
                    <th>CV RMSE (↓)</th>
                    <th>CV MAE (↓)</th>
                    <th>Holdout Metrics</th>
                    <th>Latency</th>
                    <th>Action</th>
                  </tr>`
            }
          </thead>
          <tbody>
            ${candidates
              .map((cand) => {
                const isOk = cand.status === "ok" || cand.status === "partial_timeout_guardrail";
                const statusClass =
                  cand.status === "ok"
                    ? "xr-bench-status-ok"
                    : cand.status === "failed"
                    ? "xr-bench-status-failed"
                    : "xr-bench-status-skipped";
                const displayName = formatModelDisplayName(cand.model_name || cand.model_type);
                const familyTag = cand.model_family === "tree" ? "Tree Ensemble" : "Linear Baseline";

                if (!isOk) {
                  const colSpan = isCls ? 7 : 6;
                  return `
                    <tr>
                      <td>
                        <strong style="color:#FFF1F2">${escapeHtml(displayName)}</strong>
                        <div style="font-size:0.72rem;color:#B9A5AB">${escapeHtml(familyTag)}</div>
                      </td>
                      <td><span class="xr-bench-status-pill ${statusClass}">${escapeHtml(cand.status || "failed")}</span></td>
                      <td colspan="${colSpan}" style="color:#FDA4AF;font-size:0.82rem">
                        ${escapeHtml(cand.error || cand.error_type || "Candidate evaluation failed or was skipped.")}
                      </td>
                    </tr>
                  `;
                }

                const holdoutHtml = isCls
                  ? `<div style="font-size:0.78rem;line-height:1.45">
                      Acc: <strong>${fmtHoMetric(cand, "accuracy", true)}</strong> | F1: <strong>${fmtHoMetric(cand, "f1_macro", true)}</strong><br/>
                      AUC: ${fmtHoMetric(cand, "roc_auc")} | Brier: ${fmtHoMetric(cand, "brier_score")}
                    </div>`
                  : `<div style="font-size:0.78rem;line-height:1.45">
                      R²: <strong>${fmtHoMetric(cand, "r2")}</strong><br/>
                      RMSE: ${fmtHoMetric(cand, "rmse")} | MAE: ${fmtHoMetric(cand, "mae")}
                    </div>`;

                const latencyHtml = `
                  <div style="font-size:0.78rem;line-height:1.45;white-space:nowrap">
                    Holdout: <strong>${Number(cand.holdout_train_time_ms || 0).toFixed(1)}</strong> / ${Number(cand.holdout_inference_time_ms || 0).toFixed(2)} ms<br/>
                    <span style="color:#B9A5AB">CV Mean: ${Number(cand.cv_train_time_ms?.mean || 0).toFixed(1)} ms (${cand.cv_folds_completed || 0} folds)</span>
                  </div>
                `;

                const metricsCells = isCls
                  ? `
                    <td>${fmtCvCell(cand, "accuracy")}</td>
                    <td>${fmtCvCell(cand, "f1_macro")}</td>
                    <td>${fmtCvCell(cand, "roc_auc")}</td>
                    <td>${fmtCvCell(cand, "brier_score")}</td>
                  `
                  : `
                    <td>${fmtCvCell(cand, "r2")}</td>
                    <td>${fmtCvCell(cand, "rmse")}</td>
                    <td>${fmtCvCell(cand, "mae")}</td>
                  `;

                return `
                  <tr>
                    <td>
                      <strong style="color:#FFF1F2">${escapeHtml(displayName)}</strong>
                      <div style="font-size:0.72rem;color:#B9A5AB">${escapeHtml(familyTag)} • <code>${escapeHtml(cand.model_type)}</code></div>
                    </td>
                    <td><span class="xr-bench-status-pill ${statusClass}">${escapeHtml(cand.status)}</span></td>
                    ${metricsCells}
                    <td>${holdoutHtml}</td>
                    <td>${latencyHtml}</td>
                    <td>
                      <button
                        type="button"
                        class="xr-btn-secondary xr-btn-sm"
                        data-use-bench-model="${escapeHtml(cand.model_type)}"
                      >
                        Use in Studio
                      </button>
                    </td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      </div>

      ${
        bench.comparison_summary?.policy_note
          ? `<div class="xr-baseline-note-box" style="margin-top:1rem">
              <strong>Benchmark Scientific Integrity Policy:</strong> ${escapeHtml(bench.comparison_summary.policy_note)}
              ${isSyntheticSource ? " Results on built-in datasets reflect synthetic demonstration data rather than real clinical or financial outcomes." : ""}
            </div>`
          : ""
      }
    `;
  }

  return `
    ${renderAssistantHUD(state)}
    <section class="xr-card">
      <div class="xr-card-header">
        <div>
          <h2 class="xr-card-title">Fair Multi-Model Benchmarking Studio</h2>
          <p class="xr-card-desc">
            Compare Linear Baselines against Random Forest &amp; Gradient Boosting on frozen holdout splits and fold-isolated K-Fold cross-validation without data leakage.
          </p>
        </div>
        <button type="button" class="xr-btn-secondary xr-btn-sm" data-nav-view="workspace">
          ← Back to Predict Risk Wizard
        </button>
      </div>

      <div class="xr-bench-controls-grid">
        <div class="xr-field">
          <label for="xr-bench-dataset-select" class="xr-label">Benchmark Dataset Source</label>
          <select id="xr-bench-dataset-select" class="xr-select" ${state.isBenchmarking ? "disabled" : ""}>
            ${optionsHtml || `<option value="">Loading datasets...</option>`}
          </select>
        </div>

        <div class="xr-field">
          <label for="xr-bench-cv-folds" class="xr-label">Cross-Validation Folds</label>
          <select id="xr-bench-cv-folds" class="xr-select" ${state.isBenchmarking ? "disabled" : ""}>
            ${[2, 3, 4, 5]
              .map(
                (k) =>
                  `<option value="${k}" ${Number(state.benchmarkCvFolds) === k ? "selected" : ""}>${k}-Fold CV</option>`
              )
              .join("")}
          </select>
        </div>

        <div class="xr-field">
          <label for="xr-bench-seed" class="xr-label">Random Seed</label>
          <input
            id="xr-bench-seed"
            type="number"
            min="0"
            max="99999"
            class="xr-input"
            value="${escapeHtml(state.benchmarkRandomSeed)}"
            ${state.isBenchmarking ? "disabled" : ""}
          />
        </div>

        <button
          id="xr-run-benchmark-btn"
          type="button"
          class="xr-btn-primary"
          ${!ctx.isReady || state.isBenchmarking ? "disabled" : ""}
        >
          ${state.isBenchmarking ? "Benchmarking Models..." : "Run Fair Model Benchmark"}
        </button>
      </div>

      <div style="margin-bottom:1.1rem;font-size:0.78rem;color:#B9A5AB;display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap">
        <span>Active Target Source:</span>
        <strong style="color:#FFF1F2">${escapeHtml(ctx.label)}</strong>
        <span class="xr-bench-status-pill ${ctx.isSynthetic ? "xr-bench-status-skipped" : "xr-bench-status-ok"}">
          ${ctx.isSynthetic ? "Synthetic Demo Sector Data" : "User / Real Data"}
        </span>
        ${ctx.targetColumn ? `<span>• Target: <code>${escapeHtml(ctx.targetColumn)}</code></span>` : ""}
      </div>

      ${bodyHtml}
    </section>
  `;
}

function renderAboutView() {
  return `
    <section class="xr-about-proto-card">
      <div>
        <h2 class="xr-card-title" style="font-size:1.45rem;margin-bottom:0.4rem">About the Project</h2>
        <div style="font-size:0.95rem;color:var(--xr-primary);font-weight:700;margin-bottom:1.5rem">
          An Explainable Machine Learning Framework for Reliable Risk Prediction
        </div>

        <h3 class="xr-about-h3">Project Overview</h3>
        <p class="xr-about-p">
          This project aims to predict risk across multiple sectors using machine learning models and provide explainable insights to ensure transparency, reliability, and trust in AI-driven decision making.
        </p>

        <h3 class="xr-about-h3">Key Features</h3>
        <ul class="xr-features-checklist">
          <li class="xr-feature-check-item">
            <span class="xr-check-circle-green">✓</span>
            <span>Multi-sector risk prediction (Finance, Healthcare, Insurance, Cybersecurity, and more)</span>
          </li>
          <li class="xr-feature-check-item">
            <span class="xr-check-circle-green">✓</span>
            <span>Explainable AI with transparent feature attribution</span>
          </li>
          <li class="xr-feature-check-item">
            <span class="xr-check-circle-green">✓</span>
            <span>User-friendly web interface with 3-step guided prediction wizard</span>
          </li>
          <li class="xr-feature-check-item">
            <span class="xr-check-circle-green">✓</span>
            <span>Reliable and accurate ML models with leakage-free holdout evaluation</span>
          </li>
          <li class="xr-feature-check-item">
            <span class="xr-check-circle-green">✓</span>
            <span>Helps in better financial and non-financial decision making</span>
          </li>
        </ul>
      </div>

      <div class="xr-about-graphic-box">
        <div class="xr-about-globe-circle">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="12" cy="12" r="10"/>
            <path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>
            <path d="M2 12h20"/>
          </svg>
        </div>
        <div class="xr-about-quote">
          "AI for a Safer, Smarter Tomorrow."
        </div>
        <div style="font-size:0.78rem;color:var(--xr-muted);line-height:1.4">
          Developed as a Final Year Major Project in Computer Science &amp; Machine Learning (CSM AI &amp; ML).
        </div>
      </div>
    </section>
  `;
}


function renderHistoryConfirmationModal() {
  if (!state.pendingDeleteTarget) return "";
  const target = state.pendingDeleteTarget;
  const isSingle = target.type === "single";

  return `
    <div class="xr-modal-overlay">
      <div class="xr-modal-card">
        <h3 style="color:#FFF1F2;margin-top:0;display:flex;align-items:center;gap:0.5rem">
          <span style="color:#E11D48">⚠</span> Confirm History Deletion
        </h3>
        <p style="color:#B9A5AB;font-size:0.9rem;line-height:1.5;margin-bottom:1.5rem">
          ${
            isSingle
              ? `Are you sure you want to permanently delete prediction record <strong>${escapeHtml(
                  target.label
                )}</strong> from the database? This action cannot be undone.`
              : `Are you sure you want to permanently clear <strong>${escapeHtml(
                  target.sector === "All" ? "ALL" : target.sector
                )}</strong> prediction records from the database? This action cannot be undone.`
          }
        </p>
        <div style="display:flex;justify-content:flex-end;gap:0.75rem">
          <button
            type="button"
            class="xr-btn-secondary"
            id="xr-cancel-delete-btn"
            ${state.isDeletingHistory ? "disabled" : ""}
          >
            Cancel
          </button>
          <button
            type="button"
            class="xr-btn-primary"
            id="xr-confirm-delete-btn"
            style="background:#E11D48;border-color:#FB7185"
            ${state.isDeletingHistory ? "disabled" : ""}
          >
            ${state.isDeletingHistory ? "Deleting..." : "Confirm Delete"}
          </button>
        </div>
      </div>
    </div>
  `;
}

function render() {
  const root = document.getElementById("root");

  // Dynamic Sector Accent Activation (Charcoal × Crimson Theme)
  const currentAssistant = typeof getActiveAssistant === "function" ? getActiveAssistant(state) : null;
  const currentAccent = currentAssistant ? currentAssistant.theme : (SECTOR_ACCENTS[getActiveSector(state)] || "#22D3EE");
  const currentAccentRgb = typeof hexToRgb === "function" ? hexToRgb(currentAccent) : "34, 211, 238";
  if (typeof document !== "undefined" && document.documentElement) {
    document.documentElement.style.setProperty("--xr-sector-accent", currentAccent);
    document.documentElement.style.setProperty("--xr-sector-accent-rgb", currentAccentRgb);
  }
  if (!root) {
    console.warn("[XRisk] #root container not found in DOM.");
    return;
  }

  try {
    if (state.activeView === "landing") {
      root.innerHTML = renderLandingView();
      bindEvents();
      return;
    }

    let activeContentHtml = "";
    if (state.authChecking) {
      activeContentHtml = `
        <section class="xr-xai-state-card">
          <div class="xr-spinner" style="margin:0 auto 0.85rem"></div>
          <p style="color:#B9A5AB;font-size:0.9rem;margin:0">Verifying authenticated session...</p>
        </section>
      `;
    } else if (state.activeView === "auth" || (PROTECTED_VIEWS.has(state.activeView) && !state.authUser)) {
      if (state.activeView !== "auth" && !state.pendingPostAuthView) {
        state.pendingPostAuthView = state.activeView;
      }
      if (!state.authNotice && !state.authError && state.pendingPostAuthView) {
        state.authNotice = "Please sign in or register to access this XRisk workspace.";
      }
      activeContentHtml = renderAuthView();
    } else if (state.activeView === "dashboard") {
      activeContentHtml = renderDashboardView();
    } else if (state.activeView === "library") {
      activeContentHtml = renderDatasetLibraryView();
    } else if (state.activeView === "explainability") {
      activeContentHtml = renderExplainabilityView();
    } else if (state.activeView === "insights") {
      activeContentHtml = renderInsightsView();
    } else if (state.activeView === "benchmark") {
      activeContentHtml = renderBenchmarkView();
    } else if (state.activeView === "history") {
      activeContentHtml = renderHistoryView();
    } else if (state.activeView === "about") {
      activeContentHtml = renderAboutView();
    } else {
      activeContentHtml = renderWorkspaceView();
    }

    root.innerHTML = `
      <div class="xr-app-layout">
        ${renderSidebar()}
        <div class="xr-viewport">
          ${renderTopBar()}
          <main class="xr-main">
            ${
              state.healthError
                ? `<div class="xr-alert xr-alert-warn" role="alert">
                    <div><strong>Backend Connection Notice:</strong> ${escapeHtml(
                      state.healthError
                    )} (API Base URL: <code>${escapeHtml(
                    getApiBaseUrl()
                  )}</code>)</div>
                    <button id="xr-retry-health-btn" type="button" class="xr-btn-secondary">Retry</button>
                   </div>`
                : ""
            }

            ${
              state.uiError
                ? `<div class="xr-alert xr-alert-error" role="alert">
                    <div>
                      <strong>${escapeHtml(state.uiError.title)}:</strong> ${escapeHtml(
                    state.uiError.message
                  )}
                      ${
                        state.uiError.details
                          ? `<pre class="xr-error-details">${escapeHtml(
                              JSON.stringify(state.uiError.details, null, 2)
                            )}</pre>`
                          : ""
                      }
                    </div>
                   </div>`
                : ""
            }

            ${activeContentHtml}
          </main>

          <footer class="xr-footer">
            <span>XRisk — An Explainable Machine Learning Framework for Reliable Risk Prediction (12 Industry Sectors)</span>
            <span>API Endpoint: ${escapeHtml(getApiBaseUrl())}</span>
          </footer>
        </div>
      </div>
      ${renderAssistantModal(state)}
      ${renderHistoryConfirmationModal()}
    `;

    bindEvents();
  } catch (renderErr) {
    console.error("[XRisk] Rendering exception:", renderErr);
    root.innerHTML = `
      <div class="xr-fatal-error-card">
        <h2 style="color:#f43f5e;margin-top:0;display:flex;align-items:center;gap:0.5rem">
          <span>⚠</span> View Render Exception
        </h2>
        <p style="color:#94a3b8">An unexpected issue occurred while rendering the <strong>${escapeHtml(state.activeView || "current")}</strong> view.</p>
        <pre style="background:rgba(0,0,0,0.5);padding:1rem;border-radius:8px;color:#fda4af;white-space:pre-wrap;font-size:0.85rem;overflow-x:auto">${escapeHtml(renderErr.stack || renderErr.message || String(renderErr))}</pre>
        <div style="margin-top:1.25rem;display:flex;gap:0.75rem">
          <button type="button" class="xr-btn-royal" onclick="window.__XRISK_RESET_TO_LANDING__()">Return to Home View</button>
          <button type="button" class="xr-btn-secondary" onclick="window.location.reload()">Reload Page</button>
        </div>
      </div>
    `;
  }
}

function bindEvents() {
  document
    .getElementById("xr-check-health-btn")
    ?.addEventListener("click", checkHealth);
  document
    .getElementById("xr-retry-health-btn")
    ?.addEventListener("click", checkHealth);

  document.querySelectorAll("[data-nav-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetView = btn.getAttribute("data-nav-view");
      state.uiError = null;
      if (!state.authUser && PROTECTED_VIEWS.has(targetView)) {
        state.pendingPostAuthView = targetView;
        state.activeView = "auth";
        if (!state.authError && !state.authNotice) {
          state.authNotice = "Please sign in or register to access this XRisk workspace.";
        }
        window.scrollTo({ top: 0, behavior: "smooth" });
        render();
        return;
      }
      state.activeView = targetView;
      if (state.authUser && targetView && targetView !== "landing" && targetView !== "auth") {
        persistActiveViewSession(targetView);
      } else if (targetView === "landing") {
        clearActiveViewSession();
      }
      if (targetView === "history" && state.authUser) {
        loadHistoryFromServer({ page: 1, sector: state.historySectorFilter });
      }
      window.scrollTo({ top: 0, behavior: "smooth" });
      render();
    });
  });

  document.querySelectorAll("[data-wizard-step]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const step = Number(btn.getAttribute("data-wizard-step"));
      if (step >= 1 && step <= 3) {
        state.wizardStep = step;
        state.uiError = null;
        window.scrollTo({ top: 0, behavior: "smooth" });
        render();
      }
    });
  });

  document
    .getElementById("xr-goto-step2-btn")
    ?.addEventListener("click", () => {
      syncCustomInputDefaults(true);
      state.wizardStep = 2;
      window.scrollTo({ top: 0, behavior: "smooth" });
      render();
    });

  document
    .getElementById("xr-goto-step2-top-btn")
    ?.addEventListener("click", () => {
      syncCustomInputDefaults(true);
      state.wizardStep = 2;
      window.scrollTo({ top: 0, behavior: "smooth" });
      render();
    });

  document
    .getElementById("xr-step3-edit-inputs-btn")
    ?.addEventListener("click", () => {
      state.wizardStep = 2;
      window.scrollTo({ top: 0, behavior: "smooth" });
      render();
    });

  document
    .getElementById("xr-step3-select-data-btn")
    ?.addEventListener("click", () => {
      state.wizardStep = 1;
      window.scrollTo({ top: 0, behavior: "smooth" });
      render();
    });

  document.querySelectorAll("[data-wizard-sector]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.wizardSectorFilter =
        btn.getAttribute("data-wizard-sector") || "All";
      render();
    });
  });

  document.querySelectorAll("[data-feature-input]").forEach((el) => {
    const col = el.getAttribute("data-feature-input");
    const fType = el.getAttribute("data-feature-type");
    const handler = (e) => {
      if (!col) return;
      const rawVal = e.target.value;
      if (fType === "numerical") {
        const parsed = Number(rawVal);
        state.customInputRecord[col] =
          rawVal !== "" && !Number.isNaN(parsed) ? parsed : rawVal;
      } else {
        state.customInputRecord[col] = rawVal;
      }
    };
    el.addEventListener("input", handler);
    el.addEventListener("change", handler);
  });

  document
    .getElementById("xr-reset-defaults-btn")
    ?.addEventListener("click", () => {
      syncCustomInputDefaults(false);
      render();
    });

  document.querySelectorAll("[data-load-sample-row]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.getAttribute("data-load-sample-row")) || 0;
      loadSampleRowIntoCustomInput(idx);
      render();
    });
  });

  document.querySelectorAll("[data-landing-sector]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sec = btn.getAttribute("data-landing-sector") || "All";
      state.selectedSectorFilter = sec;
      if (!state.authUser) {
        state.pendingPostAuthView = "library";
        state.activeView = "auth";
        state.authNotice = "Please sign in or register to explore sector datasets.";
      } else {
        state.activeView = "library";
        persistActiveViewSession("library");
      }
      window.scrollTo({ top: 0, behavior: "smooth" });
      render();
    });
  });

  document
    .getElementById("xr-hero-upload-btn")
    ?.addEventListener("click", () => {
      state.sourceMode = "upload";
      state.activeView = "workspace";
      state.wizardStep = 1;
      state.uiError = null;
      render();
    });

  document
    .getElementById("xr-lib-goto-upload-btn")
    ?.addEventListener("click", () => {
      state.sourceMode = "upload";
      state.activeView = "workspace";
      state.wizardStep = 1;
      render();
    });

  document
    .getElementById("xr-lib-goto-url-btn")
    ?.addEventListener("click", () => {
      state.sourceMode = "url";
      state.activeView = "workspace";
      state.wizardStep = 1;
      render();
    });

  document.querySelectorAll("[data-source-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.getAttribute("data-source-mode");
      state.sourceMode = mode;
      state.uiError = null;
      state.importSuccessMsg = null;
      render();
    });
  });

  document
    .getElementById("xr-open-library-btn")
    ?.addEventListener("click", () => {
      state.activeView = "library";
      render();
    });

  document
    .getElementById("xr-quick-library-select")
    ?.addEventListener("change", (e) => {
      const id = e.target.value;
      if (id) handleUseDataset(id, false, false);
    });

  document.querySelectorAll("[data-sector-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedSectorFilter =
        btn.getAttribute("data-sector-filter") || "All";
      render();
    });
  });

  document
    .getElementById("xr-lib-task-filter")
    ?.addEventListener("change", (e) => {
      state.selectedTaskFilter = e.target.value;
      render();
    });

  document
    .getElementById("xr-lib-origin-filter")
    ?.addEventListener("change", (e) => {
      state.selectedOriginFilter = e.target.value;
      render();
    });

  document.getElementById("xr-lib-sort")?.addEventListener("change", (e) => {
    state.sortBy = e.target.value;
    render();
  });

  document
    .getElementById("xr-reset-lib-filters")
    ?.addEventListener("click", () => {
      state.selectedSectorFilter = "All";
      state.selectedTaskFilter = "All";
      state.selectedOriginFilter = "All";
      state.searchQuery = "";
      render();
    });

  const searchInput = document.getElementById("xr-library-search");
  if (searchInput) {
    searchInput.addEventListener("input", (e) => {
      state.searchQuery = e.target.value;
      const pos = e.target.selectionStart;
      render();
      const restored = document.getElementById("xr-library-search");
      if (restored) {
        restored.focus();
        restored.setSelectionRange(pos, pos);
      }
    });
  }

  document.querySelectorAll("[data-preview-dataset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-preview-dataset");
      if (id) handlePreviewLibraryDataset(id);
    });
  });

  document.querySelectorAll("[data-delete-dataset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-delete-dataset");
      if (id) handleDeleteDataset(id);
    });
  });

  document
    .getElementById("xr-close-preview-modal")
    ?.addEventListener("click", () => {
      state.previewModalDataset = null;
      render();
    });

  document.querySelectorAll("[data-use-dataset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-use-dataset");
      if (id) handleUseDataset(id, false, false);
    });
  });

  document.querySelectorAll("[data-step2-dataset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-step2-dataset");
      if (id) handleUseDataset(id, false, true);
    });
  });

  document.querySelectorAll("[data-run-dataset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-run-dataset");
      if (id) handleUseDataset(id, true, false);
    });
  });

  // Phase 4C: History Actions & Synchronized Controls
  document.querySelectorAll("[data-restore-history-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-restore-history-id");
      if (id) handleRestoreHistory(id);
    });
  });

  document.querySelectorAll("[data-delete-history-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-delete-history-id");
      const item = (state.serverHistory || []).find(
        (r) => (r.prediction_id || r.id) === id
      );
      const label = item
        ? `${(item.dataset_info?.dataset_name || item.datasetName || "Prediction")} (${id})`
        : id;
      state.pendingDeleteTarget = {
        type: "single",
        id,
        label,
      };
      render();
    });
  });

  document
    .getElementById("xr-history-sector-select")
    ?.addEventListener("change", (e) => {
      loadHistoryFromServer({ page: 1, sector: e.target.value });
    });

  document
    .getElementById("xr-refresh-history-btn")
    ?.addEventListener("click", () => {
      loadHistoryFromServer({ page: state.historyPage, sector: state.historySectorFilter });
    });

  document
    .getElementById("xr-clear-history-btn")
    ?.addEventListener("click", () => {
      state.pendingDeleteTarget = {
        type: "clear",
        sector: state.historySectorFilter,
      };
      render();
    });

  document
    .getElementById("xr-history-prev-btn")
    ?.addEventListener("click", () => {
      if (state.historyPage > 1) {
        loadHistoryFromServer({ page: state.historyPage - 1, sector: state.historySectorFilter });
      }
    });

  document
    .getElementById("xr-history-next-btn")
    ?.addEventListener("click", () => {
      if (state.historyPage < state.historyTotalPages) {
        loadHistoryFromServer({ page: state.historyPage + 1, sector: state.historySectorFilter });
      }
    });

  document
    .getElementById("xr-cancel-delete-btn")
    ?.addEventListener("click", () => {
      state.pendingDeleteTarget = null;
      render();
    });

  document
    .getElementById("xr-confirm-delete-btn")
    ?.addEventListener("click", handleConfirmDelete);

  document.querySelectorAll("[data-view-history-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.getAttribute("data-view-history-idx"));
      const entry = state.runHistory[idx];
      if (entry && entry.result) {
        state.result = entry.result;
        state.selectedInstanceIndex = -1;
        syncExplainabilityMethodOnLoad(state.result);
        state.activeView = "workspace";
        state.wizardStep = 3;
        render();
      }
    });
  });

  document.querySelectorAll("[data-explain-history-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.getAttribute("data-explain-history-idx"));
      const entry = state.runHistory[idx];
      if (entry && entry.result) {
        state.result = entry.result;
        state.selectedInstanceIndex = -1;
        syncExplainabilityMethodOnLoad(state.result);
        state.activeView = "explainability";
        render();
      }
    });
  });

  document.querySelectorAll("[data-xai-method]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const method = btn.getAttribute("data-xai-method");
      if (method === "coefficients" || method === "shap" || method === "lime") {
        state.activeXaiMethod = method;
        saveUiPrefs({ preferredXaiMethod: method });
        if (method !== "coefficients") {
          state.xaiFallbackNotice = null;
        }
        render();
      }
    });
  });

  document.querySelectorAll("[data-auth-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.getAttribute("data-auth-mode");
      if (mode === "login" || mode === "register") {
        state.authMode = mode;
        state.authError = null;
        render();
      }
    });
  });

  document.getElementById("xr-auth-form")?.addEventListener("submit", (e) => {
    e.preventDefault();
    const form = e.currentTarget;
    const name = form.querySelector('input[name="name"]')?.value || "";
    const email = form.querySelector('input[name="email"]')?.value || "";
    const password = form.querySelector('input[name="password"]')?.value || "";
    handleAuthSubmit({ mode: state.authMode, name, email, password });
  });

  document.querySelectorAll("#xr-logout-btn, #xr-landing-logout-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      handleLogout();
    });
  });

  document.getElementById("xr-open-auth-btn")?.addEventListener("click", () => {
    state.authError = null;
    state.activeView = "auth";
    render();
  });

  document.querySelectorAll("[data-focus-primary-instance]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedInstanceIndex = -1;
      render();
    });
  });

  document.querySelectorAll("[data-dismiss-xai-fallback]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.xaiFallbackNotice = null;
      render();
    });
  });

  document
    .getElementById("xr-instance-select")
    ?.addEventListener("change", (e) => {
      state.selectedInstanceIndex = Number(e.target.value);
      render();
    });

  document
    .getElementById("csv-file-input")
    ?.addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) handleLocalFile(file);
    });

  const dropzone = document.getElementById("xr-dropzone");
  if (dropzone) {
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("xr-dropzone-active");
    });
    dropzone.addEventListener("dragleave", () => {
      dropzone.classList.remove("xr-dropzone-active");
    });
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("xr-dropzone-active");
      const dropped = e.dataTransfer?.files && e.dataTransfer.files[0];
      if (dropped) handleLocalFile(dropped);
    });
  }

  document
    .getElementById("xr-upload-sector-select")
    ?.addEventListener("change", (e) => {
      state.selectedSectorForUpload = e.target.value;
    });

  document
    .getElementById("xr-import-name-input")
    ?.addEventListener("input", (e) => {
      state.importName = e.target.value;
    });

  document
    .getElementById("xr-save-to-library-btn")
    ?.addEventListener("click", handlePersistDatasetToLibrary);

  const urlInput = document.getElementById("csv-url-input");
  if (urlInput) {
    urlInput.addEventListener("input", (e) => {
      state.csvUrl = e.target.value;
      const fetchBtn = document.getElementById("xr-fetch-url-btn");
      if (fetchBtn) {
        fetchBtn.disabled = !state.csvUrl.trim() || state.isSubmitting;
      }
    });
  }

  document
    .getElementById("xr-fetch-url-btn")
    ?.addEventListener("click", handleFetchUrlPreview);

  document
    .getElementById("target-column-select")
    ?.addEventListener("change", (e) => {
      state.targetColumn = e.target.value;
      syncCustomInputDefaults(true);
      normalizeSelectedModelForTask(resolveEffectiveTaskType());
      render();
    });

  document
    .getElementById("task-type-select")
    ?.addEventListener("change", (e) => {
      state.taskType = e.target.value;
      normalizeSelectedModelForTask(resolveEffectiveTaskType());
      render();
    });

  document
    .getElementById("model-type-select")
    ?.addEventListener("change", (e) => {
      const val = String(e.target.value || "").trim();
      state.selectedModelType = val || null;
      render();
    });

  document
    .getElementById("xr-open-benchmark-step2-btn")
    ?.addEventListener("click", () => {
      if (state.csvMeta) {
        state.benchmarkSelectedDatasetId = "__workspace__";
      }
      state.activeView = "benchmark";
      render();
    });

  document
    .getElementById("xr-bench-dataset-select")
    ?.addEventListener("change", (e) => {
      state.benchmarkSelectedDatasetId = e.target.value;
      render();
    });

  document
    .getElementById("xr-bench-cv-folds")
    ?.addEventListener("change", (e) => {
      const k = Number(e.target.value);
      if (Number.isFinite(k) && k >= 2 && k <= 5) {
        state.benchmarkCvFolds = k;
      }
    });

  document
    .getElementById("xr-bench-seed")
    ?.addEventListener("change", (e) => {
      const s = Number(e.target.value);
      if (Number.isFinite(s) && s >= 0) {
        state.benchmarkRandomSeed = Math.floor(s);
      }
    });

  document
    .getElementById("xr-run-benchmark-btn")
    ?.addEventListener("click", async () => {
      const ctx = getSelectedBenchmarkContext();
      if (!ctx.isReady || state.isBenchmarking) return;
      await executeBenchmark({
        file: ctx.file,
        csvUrl: ctx.csvUrl,
        datasetId: ctx.datasetId,
        sector: ctx.sector,
        targetColumn: ctx.targetColumn,
        taskType: ctx.taskType,
      });
    });

  document.querySelectorAll("[data-bench-metric]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-bench-metric");
      if (key) {
        state.benchmarkMetricKey = key;
        render();
      }
    });
  });

  document.querySelectorAll("[data-use-bench-model]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const chosenModel = btn.getAttribute("data-use-bench-model");
      if (!chosenModel) return;
      const ctx = getSelectedBenchmarkContext();
      if (ctx.datasetId && ctx.selectValue !== "__workspace__") {
        await handleUseDataset(ctx.datasetId, false, false);
      }
      state.selectedModelType = chosenModel;
      state.activeView = "workspace";
      state.wizardStep = 2;
      render();
    });
  });

  document
    .getElementById("test-size-select")
    ?.addEventListener("change", (e) => {
      state.testSize = Number(e.target.value);
      render();
    });

  document
    .getElementById("max-predictions-input")
    ?.addEventListener("change", (e) => {
      state.maxPredictions = Number(e.target.value);
      render();
    });

  document.getElementById("xr-reset-btn")?.addEventListener("click", () => {
    state.file = null;
    state.csvUrl = "";
    state.selectedLibraryDataset = null;
    state.csvMeta = null;
    state.columnSchema = [];
    state.customInputRecord = {};
    state.targetColumn = "";
    state.taskType = "auto";
    state.selectedModelType = null;
    state.testSize = 0.2;
    state.maxPredictions = 25;
    state.wizardStep = 1;
    state.uiError = null;
    state.importSuccessMsg = null;
    state.result = null;
    state.benchmarkResult = null;
    state.benchmarkError = null;
    render();
  });

  document
    .getElementById("xr-predict-form")
    ?.addEventListener("submit", async (e) => {
      e.preventDefault();
      await executePrediction();
    });

  // Sector card selection in Step 1
  document.querySelectorAll("[data-wizard-sector-card]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const secName = btn.getAttribute("data-wizard-sector-card");
      if (!secName) return;
      state.selectedSectorForUpload = secName;
      // Preserve custom uploaded file or fetched URL when user tags a domain sector
      if (
        (state.sourceMode === "upload" && state.file) ||
        (state.sourceMode === "url" && state.csvUrl.trim() && state.csvMeta)
      ) {
        render();
        return;
      }
      state.sourceMode = "library";
      const ds = state.libraryDatasets.find((d) => d.sector === secName);
      const fallbackId = SECTOR_INFO[secName]?.defaultDatasetId;
      const targetId = ds?.id || fallbackId;
      if (targetId) {
        handleUseDataset(targetId, false, false);
      } else {
        render();
      }
    });
  });

  // Watch Demo Modal controls
  document
    .getElementById("xr-watch-demo-btn")
    ?.addEventListener("click", () => {
      state.showDemoModal = true;
      render();
    });

  document
    .getElementById("xr-close-demo-modal")
    ?.addEventListener("click", () => {
      state.showDemoModal = false;
      render();
    });

  // -------------------------------------------------------------------------
  // Phase 2: AI Assistant System Event Listeners
  // -------------------------------------------------------------------------
  document.querySelectorAll("#xr-open-assistant-modal").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.showAssistantModal = true;
      render();
    });
  });

  document.getElementById("xr-close-assistant-modal")?.addEventListener("click", () => {
    state.showAssistantModal = false;
    render();
  });

  document.getElementById("xr-assistant-modal-backdrop")?.addEventListener("click", (e) => {
    if (e.target.id === "xr-assistant-modal-backdrop") {
      state.showAssistantModal = false;
      render();
    }
  });

  document.querySelectorAll("[data-select-assistant]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const aid = btn.getAttribute("data-select-assistant");
      if (aid) {
        state.userAssistantOverride = aid;
        state.showAssistantModal = false;
        render();
      }
    });
  });

  const handleAutoSync = () => {
    state.userAssistantOverride = null;
    state.showAssistantModal = false;
    render();
  };
  document.getElementById("xr-assistant-auto-sync")?.addEventListener("click", handleAutoSync);
  document.getElementById("xr-modal-auto-sync")?.addEventListener("click", handleAutoSync);

  document.querySelectorAll("#xr-assistant-toggle-dock").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.assistantMinimized = !state.assistantMinimized;
      saveUiPrefs({ assistantMinimized: state.assistantMinimized });
      render();
    });
  });


  document
    .getElementById("xr-close-demo-modal-btn")
    ?.addEventListener("click", () => {
      state.showDemoModal = false;
      render();
    });

  document
    .getElementById("xr-demo-backdrop")
    ?.addEventListener("click", (e) => {
      if (e.target.id === "xr-demo-backdrop") {
        state.showDemoModal = false;
        render();
      }
    });

  document
    .getElementById("xr-launch-demo-btn")
    ?.addEventListener("click", async () => {
      state.showDemoModal = false;
      const finDs =
        state.libraryDatasets.find(
          (d) =>
            d.sector === "Finance & Banking" ||
            d.id === "financial_credit_loss"
        ) || state.libraryDatasets[0];
      if (finDs) {
        await handleUseDataset(finDs.id, false, true);
      } else {
        state.activeView = "workspace";
        state.wizardStep = 1;
        render();
      }
    });
}
window.__XRISK_RESET_TO_LANDING__ = function () {
  state.activeView = "landing";
  state.uiError = null;
  window.scrollTo({ top: 0, behavior: "smooth" });
  render();
};
window.__xriskState = state;
window.__xriskRender = render;

function bootstrap() {
  try {
    scrubSensitiveLocalStorage();
    if (typeof window !== "undefined") {
      window.addEventListener("xrisk:unauthorized", (evt) => {
        clearAuthToken();
        clearActiveViewSession();
        clearSessionWorkspaceState();
        state.pendingPostAuthView = null;
        state.authError = null;
        state.authNotice =
          evt?.detail?.message ||
          "Your session expired or is unauthorized. Please sign in to continue.";
        state.activeView = "auth";
        render();
      });
    }
    const root = document.getElementById("root");
    if (!root) {
      console.error("[XRisk] Target container #root not found in document during bootstrap.");
      return;
    }
    if (getAuthToken()) {
      const savedView = readActiveViewSession();
      if (savedView) {
        state.activeView = savedView;
      }
    }
    render();
    checkHealth();
    verifyInitialSession();
  } catch (fatalInitErr) {
    console.error("[XRisk] Fatal bootstrap error:", fatalInitErr);
    const root = document.getElementById("root");
    if (root) {
      root.innerHTML = `
        <div class="xr-fatal-error-card">
          <h2 style="color:#f43f5e;margin-top:0;display:flex;align-items:center;gap:0.5rem">
            <span>⚠</span> Platform Initialization Notice
          </h2>
          <p style="color:#94a3b8">The XRisk platform encountered an error during startup:</p>
          <pre style="background:rgba(0,0,0,0.5);padding:1rem;border-radius:8px;font-size:0.85rem;color:#fda4af;overflow-x:auto;white-space:pre-wrap;">${escapeHtml(fatalInitErr.message || String(fatalInitErr))}</pre>
          <button type="button" class="xr-btn-royal" onclick="window.location.reload()" style="margin-top:1rem">
            Reload Platform
          </button>
        </div>
      `;
    }
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", bootstrap);
} else {
  bootstrap();
}

