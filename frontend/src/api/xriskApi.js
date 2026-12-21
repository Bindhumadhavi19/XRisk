/**
 * API client for the XRisk Flask backend.
 *
 * Uses VITE_API_BASE_URL when configured, defaulting to
 * http://127.0.0.1:5000/api/v1 for local development.
 * Manages JWT Bearer access tokens in sessionStorage (never storing passwords
 * or prediction inputs in localStorage) and dispatches unauthorized events on HTTP 401.
 */

const DEFAULT_API_BASE_URL = "http://127.0.0.1:5000/api/v1";
const PRODUCTION_RAILWAY_API_BASE_URL = "https://xrisk-production.up.railway.app/api/v1";
const AUTH_TOKEN_KEY = "xrisk_access_token_v1";

let inMemoryToken = null;

export function getAuthToken() {
  if (inMemoryToken) return inMemoryToken;
  try {
    if (typeof window !== "undefined" && window.sessionStorage) {
      const stored = window.sessionStorage.getItem(AUTH_TOKEN_KEY);
      if (stored) {
        inMemoryToken = stored;
        return stored;
      }
    }
  } catch (_err) {
    // Ignore sessionStorage restrictions
  }
  return null;
}

export function setAuthToken(token) {
  inMemoryToken = token || null;
  try {
    if (typeof window !== "undefined" && window.sessionStorage) {
      if (token) {
        window.sessionStorage.setItem(AUTH_TOKEN_KEY, token);
      } else {
        window.sessionStorage.removeItem(AUTH_TOKEN_KEY);
      }
    }
  } catch (_err) {
    // Ignore sessionStorage restrictions
  }
}

export function clearAuthToken() {
  setAuthToken(null);
}

function getAuthHeaderMap() {
  const token = getAuthToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

function notifyUnauthorized(message, code) {
  clearAuthToken();
  try {
    if (typeof window !== "undefined" && typeof window.dispatchEvent === "function") {
      window.dispatchEvent(
        new CustomEvent("xrisk:unauthorized", {
          detail: {
            message: message || "Your session expired or is unauthorized. Please sign in again.",
            code: code || "UNAUTHORIZED",
          },
        })
      );
    }
  } catch (_err) {
    // Ignore event dispatch failure
  }
}

export function getApiBaseUrl() {
  if (
    typeof import.meta !== "undefined" &&
    import.meta.env &&
    import.meta.env.VITE_API_BASE_URL
  ) {
    return import.meta.env.VITE_API_BASE_URL.replace(/\/+$/, "");
  }
  if (typeof window !== "undefined" && window.__XRISK_API_BASE_URL__) {
    return String(window.__XRISK_API_BASE_URL__).replace(/\/+$/, "");
  }
  if (typeof window !== "undefined" && window.location && window.location.hostname) {
    const host = window.location.hostname.toLowerCase();
    if (host.endsWith("github.io")) {
      return PRODUCTION_RAILWAY_API_BASE_URL;
    }
    if (host !== "localhost" && host !== "127.0.0.1" && host !== "::1") {
      return `${window.location.origin}/api/v1`;
    }
  }
  return DEFAULT_API_BASE_URL;
}

async function handleApiResponse(response, fallbackErrorMessage, { emitUnauthorized = true } = {}) {
  const payload = await response.json().catch(() => null);
  if (!response.ok || !payload || payload.success === false) {
    const apiErr = payload?.error || {};
    const msg = apiErr.message || `${fallbackErrorMessage} (HTTP ${response.status}).`;
    const code = apiErr.code || "API_ERROR";
    if (response.status === 401 && emitUnauthorized) {
      notifyUnauthorized(msg, code);
    }
    const error = new Error(msg);
    error.code = code;
    error.details = apiErr.details || null;
    error.status = response.status;
    throw error;
  }
  return payload.data;
}

export async function registerAccount({ name, email, password }) {
  const baseUrl = getApiBaseUrl();
  let response;
  try {
    response = await fetch(`${baseUrl}/auth/register`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify({ name, email, password }),
    });
  } catch (_networkErr) {
    const error = new Error(`Network error connecting to ${baseUrl}/auth/register.`);
    error.code = "NETWORK_ERROR";
    throw error;
  }
  const data = await handleApiResponse(response, "Registration failed", { emitUnauthorized: false });
  if (data?.access_token) {
    setAuthToken(data.access_token);
  }
  return data;
}

export async function loginAccount({ email, password }) {
  const baseUrl = getApiBaseUrl();
  let response;
  try {
    response = await fetch(`${baseUrl}/auth/login`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify({ email, password }),
    });
  } catch (_networkErr) {
    const error = new Error(`Network error connecting to ${baseUrl}/auth/login.`);
    error.code = "NETWORK_ERROR";
    throw error;
  }
  const data = await handleApiResponse(response, "Sign in failed", { emitUnauthorized: false });
  if (data?.access_token) {
    setAuthToken(data.access_token);
  }
  return data;
}

export async function fetchCurrentUser() {
  const baseUrl = getApiBaseUrl();
  let response;
  try {
    response = await fetch(`${baseUrl}/auth/me`, {
      method: "GET",
      headers: {
        Accept: "application/json",
        ...getAuthHeaderMap(),
      },
    });
  } catch (_networkErr) {
    const error = new Error(`Cannot verify active session at ${baseUrl}/auth/me.`);
    error.code = "NETWORK_ERROR";
    throw error;
  }
  return handleApiResponse(response, "Session check failed");
}

export async function logoutAccount() {
  const baseUrl = getApiBaseUrl();
  const headers = {
    Accept: "application/json",
    ...getAuthHeaderMap(),
  };
  clearAuthToken();
  try {
    await fetch(`${baseUrl}/auth/logout`, {
      method: "POST",
      headers,
    });
  } catch (_err) {
    // Token is already cleared locally
  }
}

export async function fetchBackendHealth() {
  const baseUrl = getApiBaseUrl();
  let response;
  try {
    response = await fetch(`${baseUrl}/health`, {
      method: "GET",
      headers: { Accept: "application/json" },
    });
  } catch (_networkErr) {
    const error = new Error(
      `Cannot reach XRisk backend at ${baseUrl}. Ensure the Flask server is running.`
    );
    error.code = "NETWORK_ERROR";
    throw error;
  }
  return handleApiResponse(response, "Health check failed", { emitUnauthorized: false });
}

export async function fetchDatasetLibrary() {
  const baseUrl = getApiBaseUrl();
  let response;
  try {
    response = await fetch(`${baseUrl}/datasets`, {
      method: "GET",
      headers: {
        Accept: "application/json",
        ...getAuthHeaderMap(),
      },
    });
  } catch (_networkErr) {
    const error = new Error(
      `Cannot reach XRisk Dataset Library at ${baseUrl}/datasets.`
    );
    error.code = "NETWORK_ERROR";
    throw error;
  }
  return handleApiResponse(response, "Failed to load Dataset Library");
}

export async function fetchDatasetById(datasetId) {
  const baseUrl = getApiBaseUrl();
  let response;
  try {
    response = await fetch(
      `${baseUrl}/datasets/${encodeURIComponent(datasetId)}`,
      {
        method: "GET",
        headers: {
          Accept: "application/json",
          ...getAuthHeaderMap(),
        },
      }
    );
  } catch (_networkErr) {
    const error = new Error(
      `Cannot load dataset '${datasetId}' from ${baseUrl}.`
    );
    error.code = "NETWORK_ERROR";
    throw error;
  }
  return handleApiResponse(response, "Failed to load dataset preview");
}

export async function previewCsvFromUrl(csvUrl) {
  const baseUrl = getApiBaseUrl();
  let response;
  try {
    response = await fetch(`${baseUrl}/datasets/preview-url`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
        ...getAuthHeaderMap(),
      },
      body: JSON.stringify({ csv_url: csvUrl }),
    });
  } catch (_networkErr) {
    const error = new Error(
      `Network error connecting to ${baseUrl}/datasets/preview-url.`
    );
    error.code = "NETWORK_ERROR";
    throw error;
  }
  return handleApiResponse(response, "Remote CSV URL validation failed");
}

export async function importDatasetToLibrary({
  file = null,
  csvUrl = "",
  name,
  sector = "Other / Custom",
  description = "",
  targetColumn = "",
  taskType = "auto",
}) {
  const baseUrl = getApiBaseUrl();
  let response;

  try {
    if (file) {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("name", name);
      formData.append("sector", sector);
      formData.append("description", description);
      if (targetColumn) formData.append("target_column", targetColumn);
      if (taskType) formData.append("task_type", taskType);

      response = await fetch(`${baseUrl}/datasets/import`, {
        method: "POST",
        headers: { ...getAuthHeaderMap() },
        body: formData,
      });
    } else {
      response = await fetch(`${baseUrl}/datasets/import`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
          ...getAuthHeaderMap(),
        },
        body: JSON.stringify({
          csv_url: csvUrl,
          name,
          sector,
          description,
          target_column: targetColumn,
          task_type: taskType,
        }),
      });
    }
  } catch (_networkErr) {
    const error = new Error(
      `Network error connecting to ${baseUrl}/datasets/import.`
    );
    error.code = "NETWORK_ERROR";
    throw error;
  }

  return handleApiResponse(response, "Dataset import failed");
}

export async function deleteDatasetFromLibrary(datasetId) {
  const baseUrl = getApiBaseUrl();
  let response;
  try {
    response = await fetch(
      `${baseUrl}/datasets/${encodeURIComponent(datasetId)}`,
      {
        method: "DELETE",
        headers: {
          Accept: "application/json",
          ...getAuthHeaderMap(),
        },
      }
    );
  } catch (_networkErr) {
    const error = new Error(
      `Network error connecting to ${baseUrl}/datasets/${datasetId}.`
    );
    error.code = "NETWORK_ERROR";
    throw error;
  }
  return handleApiResponse(response, "Dataset deletion failed");
}

function _buildTabularRequestPayload({
  file = null,
  csvUrl = "",
  datasetId = "",
  sector = "Other / Custom",
  targetColumn,
  taskType = "auto",
  testSize = 0.2,
  randomSeed = 42,
  extraFields = {},
}) {
  if (file) {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("target_column", targetColumn);
    formData.append("sector", sector);
    formData.append("task_type", taskType);
    formData.append("test_size", String(testSize));
    formData.append("random_seed", String(randomSeed));
    Object.entries(extraFields).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== "") {
        formData.append(k, typeof v === "object" ? JSON.stringify(v) : String(v));
      }
    });
    return { isMultipart: true, body: formData };
  }

  const jsonBody = {
    target_column: targetColumn,
    sector,
    task_type: taskType,
    test_size: Number(testSize),
    random_seed: Number(randomSeed),
    ...extraFields,
  };
  if (datasetId) {
    jsonBody.dataset_id = datasetId;
  } else if (csvUrl) {
    jsonBody.csv_url = csvUrl;
  }
  return { isMultipart: false, body: JSON.stringify(jsonBody) };
}

export async function runPredictionRequest({
  file = null,
  csvUrl = "",
  datasetId = "",
  sector = "Other / Custom",
  targetColumn,
  taskType = "auto",
  modelType = "",
  testSize = 0.2,
  randomSeed = 42,
  maxPredictions = 25,
  inputRecord = null,
}) {
  const baseUrl = getApiBaseUrl();
  const extraFields = { max_predictions: Number(maxPredictions) };
  if (modelType && typeof modelType === "string" && modelType.trim()) {
    extraFields.model_type = modelType.trim();
  }
  if (inputRecord && typeof inputRecord === "object") {
    extraFields.input_record = inputRecord;
  }

  const { isMultipart, body } = _buildTabularRequestPayload({
    file,
    csvUrl,
    datasetId,
    sector,
    targetColumn,
    taskType,
    testSize,
    randomSeed,
    extraFields,
  });

  let response;
  try {
    response = await fetch(`${baseUrl}/predictions/run`, {
      method: "POST",
      headers: isMultipart
        ? { ...getAuthHeaderMap() }
        : {
            "Content-Type": "application/json",
            Accept: "application/json",
            ...getAuthHeaderMap(),
          },
      body,
    });
  } catch (_networkErr) {
    const error = new Error(
      `Network error connecting to ${baseUrl}/predictions/run. Make sure the Flask backend is running on port 5000.`
    );
    error.code = "NETWORK_ERROR";
    throw error;
  }

  return handleApiResponse(response, "Prediction request failed");
}

export async function runModelBenchmarkRequest({
  file = null,
  csvUrl = "",
  datasetId = "",
  sector = "Other / Custom",
  targetColumn,
  taskType = "auto",
  testSize = 0.2,
  randomSeed = 42,
  cvFolds = 5,
  candidateModels = null,
  enableCv = true,
  timeoutMs = 45000,
}) {
  const baseUrl = getApiBaseUrl();
  const extraFields = {
    cv_folds: Number(cvFolds),
    enable_cv: Boolean(enableCv),
  };
  if (Array.isArray(candidateModels) && candidateModels.length > 0) {
    extraFields.candidate_models = candidateModels;
  }

  const { isMultipart, body } = _buildTabularRequestPayload({
    file,
    csvUrl,
    datasetId,
    sector,
    targetColumn,
    taskType,
    testSize,
    randomSeed,
    extraFields,
  });

  const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  const timerId =
    controller && timeoutMs > 0
      ? setTimeout(() => controller.abort(), timeoutMs)
      : null;

  let response;
  try {
    response = await fetch(`${baseUrl}/predictions/benchmark`, {
      method: "POST",
      headers: isMultipart
        ? { ...getAuthHeaderMap() }
        : {
            "Content-Type": "application/json",
            Accept: "application/json",
            ...getAuthHeaderMap(),
          },
      body,
      signal: controller ? controller.signal : undefined,
    });
  } catch (err) {
    if (err && err.name === "AbortError") {
      const timeoutErr = new Error(
        `Model benchmark request exceeded ${Math.round(timeoutMs / 1000)}s client timeout.`
      );
      timeoutErr.code = "TIMEOUT_ERROR";
      throw timeoutErr;
    }
    const error = new Error(
      `Network error connecting to ${baseUrl}/predictions/benchmark.`
    );
    error.code = "NETWORK_ERROR";
    throw error;
  } finally {
    if (timerId !== null) clearTimeout(timerId);
  }

  return handleApiResponse(response, "Model benchmark execution failed");
}

export async function fetchPredictionHistory({
  page = 1,
  limit = 10,
  sector = "",
} = {}) {
  const baseUrl = getApiBaseUrl();
  const query = new URLSearchParams();
  if (page) query.set("page", String(page));
  if (limit) query.set("limit", String(limit));
  if (sector && sector !== "All") query.set("sector", sector);

  let response;
  try {
    response = await fetch(`${baseUrl}/predictions/history?${query.toString()}`, {
      method: "GET",
      headers: {
        Accept: "application/json",
        ...getAuthHeaderMap(),
      },
    });
  } catch (_networkErr) {
    const error = new Error(
      `Cannot reach XRisk backend at ${baseUrl}/predictions/history.`
    );
    error.code = "NETWORK_ERROR";
    throw error;
  }

  const payload = await response.json().catch(() => null);
  if (!response.ok || !payload || payload.success === false) {
    const apiErr = payload?.error || {};
    const msg = apiErr.message || `Failed to fetch prediction history (HTTP ${response.status}).`;
    const code = apiErr.code || "API_ERROR";
    if (response.status === 401) {
      notifyUnauthorized(msg, code);
    }
    const error = new Error(msg);
    error.code = code;
    error.details = apiErr.details || null;
    error.status = response.status;
    throw error;
  }

  return {
    items: payload.data || [],
    meta: payload.meta || {
      total: (payload.data || []).length,
      page: Number(page) || 1,
      limit: Number(limit) || 10,
      pages: Math.max(1, Math.ceil(((payload.data || []).length) / (Number(limit) || 10))),
    },
  };
}

export async function fetchPredictionHistoryRecord(predictionId) {
  const baseUrl = getApiBaseUrl();
  let response;
  try {
    response = await fetch(
      `${baseUrl}/predictions/history/${encodeURIComponent(predictionId)}`,
      {
        method: "GET",
        headers: {
          Accept: "application/json",
          ...getAuthHeaderMap(),
        },
      }
    );
  } catch (_networkErr) {
    const error = new Error(
      `Cannot load prediction record '${predictionId}' from ${baseUrl}.`
    );
    error.code = "NETWORK_ERROR";
    throw error;
  }
  return handleApiResponse(response, "Failed to load prediction record");
}

export async function deletePredictionHistoryRecord(predictionId) {
  const baseUrl = getApiBaseUrl();
  let response;
  try {
    response = await fetch(
      `${baseUrl}/predictions/history/${encodeURIComponent(predictionId)}`,
      {
        method: "DELETE",
        headers: {
          Accept: "application/json",
          ...getAuthHeaderMap(),
        },
      }
    );
  } catch (_networkErr) {
    const error = new Error(
      `Cannot delete prediction record '${predictionId}' from ${baseUrl}.`
    );
    error.code = "NETWORK_ERROR";
    throw error;
  }
  return handleApiResponse(response, "Failed to delete prediction record");
}

export async function clearPredictionHistory({ sector = "" } = {}) {
  const baseUrl = getApiBaseUrl();
  const query = sector && sector !== "All" ? `?sector=${encodeURIComponent(sector)}` : "";
  let response;
  try {
    response = await fetch(`${baseUrl}/predictions/history${query}`, {
      method: "DELETE",
      headers: {
        Accept: "application/json",
        ...getAuthHeaderMap(),
      },
    });
  } catch (_networkErr) {
    const error = new Error(
      `Cannot clear prediction history from ${baseUrl}.`
    );
    error.code = "NETWORK_ERROR";
    throw error;
  }
  return handleApiResponse(response, "Failed to clear prediction history");
}
