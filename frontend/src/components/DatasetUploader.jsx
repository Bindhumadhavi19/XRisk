import React, { useState } from "react";
import { formatIndianNumber } from "../utils/localeFormatters";

export function DatasetUploader({
  sourceMode,
  onSourceModeChange,
  file,
  csvUrl,
  onCsvUrlChange,
  onFetchUrlPreview,
  isFetchingUrl,
  selectedLibraryDataset,
  onOpenLibrary,
  csvMeta,
  targetColumn,
  taskType,
  selectedModelType = null,
  availableModels = [],
  testSize,
  maxPredictions,
  isSubmitting,
  onFileChange,
  onTargetChange,
  onTaskTypeChange,
  onModelTypeChange,
  onOpenBenchmark,
  onTestSizeChange,
  onMaxPredictionsChange,
  onSubmit,
  onReset,
}) {
  const [isDragOver, setIsDragOver] = useState(false);

  const handleFileInput = (e) => {
    const selected = e.target.files && e.target.files[0];
    if (selected) {
      onFileChange(selected);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    if (isSubmitting) return;
    const dropped = e.dataTransfer?.files && e.dataTransfer.files[0];
    if (dropped) {
      onSourceModeChange("upload");
      onFileChange(dropped);
    }
  };

  const hasReadyDataset = Boolean(
    csvMeta &&
      ((sourceMode === "upload" && file) ||
        (sourceMode === "url" && csvUrl.trim()) ||
        (sourceMode === "library" && selectedLibraryDataset))
  );

  return (
    <section className="xr-card" aria-labelledby="upload-section-heading">
      <div className="xr-card-header">
        <div>
          <h2 id="upload-section-heading" className="xr-card-title">
            1. Dataset Source &amp; Target Configuration
          </h2>
          <p className="xr-card-desc">
            Choose a dataset source below (Local CSV file, Public CSV URL, or the
            6-sector Built-in Dataset Library). Preprocessing is fitted strictly on
            the training split to prevent data leakage.
          </p>
        </div>
        {csvMeta && (
          <button
            type="button"
            className="xr-btn-secondary"
            onClick={onReset}
            disabled={isSubmitting}
          >
            Clear Dataset
          </button>
        )}
      </div>

      <div className="xr-source-switcher" role="tablist" aria-label="Dataset input source">
        <button
          type="button"
          className={`xr-source-tab ${
            sourceMode === "upload" ? "xr-source-tab-active" : ""
          }`}
          onClick={() => onSourceModeChange("upload")}
          disabled={isSubmitting}
        >
          Upload Local CSV
        </button>
        <button
          type="button"
          className={`xr-source-tab ${
            sourceMode === "url" ? "xr-source-tab-active" : ""
          }`}
          onClick={() => onSourceModeChange("url")}
          disabled={isSubmitting}
        >
          Import CSV from Public URL
        </button>
        <button
          type="button"
          className={`xr-source-tab ${
            sourceMode === "library" ? "xr-source-tab-active" : ""
          }`}
          onClick={() => {
            onSourceModeChange("library");
            if (!selectedLibraryDataset) {
              onOpenLibrary();
            }
          }}
          disabled={isSubmitting}
        >
          Built-in Dataset Library
        </button>
      </div>

      <form onSubmit={onSubmit} className="xr-form-grid">
        {sourceMode === "upload" && (
          <div className="xr-field xr-field-full">
            <label htmlFor="csv-file-input" className="xr-label">
              Local CSV File (Drag &amp; Drop or Browse) <span className="xr-req">*</span>
            </label>
            <div
              className={`xr-dropzone ${isDragOver ? "xr-dropzone-active" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragOver(true);
              }}
              onDragLeave={() => setIsDragOver(false)}
              onDrop={handleDrop}
            >
              <input
                id="csv-file-input"
                type="file"
                accept=".csv,text/csv"
                onChange={handleFileInput}
                disabled={isSubmitting}
                className="xr-file-input"
              />
              <span className="xr-dropzone-hint">
                Drag and drop a <code>.csv</code> file here from anywhere on your
                computer, or click above to browse (max 25 MB, minimum 10 valid rows).
              </span>
            </div>
            {file && csvMeta && (
              <div className="xr-file-meta">
                <span>
                  <strong>File:</strong> {file.name} (
                  {(file.size / 1024).toFixed(1)} KB)
                </span>
                <span>
                  <strong>Columns:</strong> {csvMeta.headers.length}
                </span>
                <span>
                  <strong>Data Rows:</strong> {csvMeta.rowCount}
                </span>
              </div>
            )}
          </div>
        )}

        {sourceMode === "url" && (
          <div className="xr-field xr-field-full">
            <label htmlFor="csv-url-input" className="xr-label">
              Public HTTP/HTTPS CSV URL <span className="xr-req">*</span>
            </label>
            <div className="xr-url-row">
              <input
                id="csv-url-input"
                type="url"
                placeholder="https://raw.githubusercontent.com/.../dataset.csv"
                value={csvUrl}
                onChange={(e) => onCsvUrlChange(e.target.value)}
                disabled={isSubmitting || isFetchingUrl}
                className="xr-input xr-url-input"
              />
              <button
                type="button"
                className="xr-btn-secondary"
                onClick={onFetchUrlPreview}
                disabled={!csvUrl.trim() || isSubmitting || isFetchingUrl}
              >
                {isFetchingUrl ? "Validating & Fetching..." : "Fetch & Preview CSV"}
              </button>
            </div>
            <span className="xr-field-hint">
              SSRF-protected: only public HTTP/HTTPS raw CSV links are permitted
              (localhost, private IPs, and internal metadata endpoints are blocked).
            </span>
            {csvMeta && csvMeta.sourceUrl && (
              <div className="xr-file-meta">
                <span>
                  <strong>Remote File:</strong> {csvMeta.filename}
                </span>
                <span>
                  <strong>Columns:</strong> {csvMeta.headers.length}
                </span>
                <span>
                  <strong>Data Rows:</strong> {csvMeta.rowCount}
                </span>
              </div>
            )}
          </div>
        )}

        {sourceMode === "library" && (
          <div className="xr-field xr-field-full">
            <div className="xr-library-banner">
              {selectedLibraryDataset ? (
                <div>
                  <span className="xr-sector-tag">
                    {selectedLibraryDataset.sector}
                  </span>{" "}
                  <strong>{selectedLibraryDataset.name}</strong> —{" "}
                  <span>
                    {formatIndianNumber(selectedLibraryDataset.row_count, { maxFractionDigits: 0 })} rows,{" "}
                    {selectedLibraryDataset.column_count} columns (
                    <em>{selectedLibraryDataset.license}</em>)
                  </span>
                </div>
              ) : (
                <div>
                  No library dataset selected yet. Choose a dataset from the
                  6-sector Dataset Library.
                </div>
              )}
              <button
                type="button"
                className="xr-btn-secondary"
                onClick={onOpenLibrary}
              >
                Browse Dataset Library (6 Sectors)
              </button>
            </div>
          </div>
        )}

        <div className="xr-field">
          <label htmlFor="target-column-select" className="xr-label">
            Target Column to Predict <span className="xr-req">*</span>
          </label>
          <select
            id="target-column-select"
            value={targetColumn}
            onChange={(e) => onTargetChange(e.target.value)}
            disabled={!csvMeta || isSubmitting}
            className="xr-select"
            required
          >
            <option value="">
              {csvMeta
                ? "-- Select target column --"
                : "Load a dataset first to inspect columns"}
            </option>
            {csvMeta &&
              csvMeta.headers.map((col) => (
                <option key={col} value={col}>
                  {col}
                </option>
              ))}
          </select>
        </div>

        <div className="xr-field">
          <label htmlFor="task-type-select" className="xr-label">
            Prediction Task Mode
          </label>
          <select
            id="task-type-select"
            value={taskType}
            onChange={(e) => onTaskTypeChange(e.target.value)}
            disabled={!csvMeta || isSubmitting}
            className="xr-select"
          >
            <option value="auto">Auto-Detect from Target Column</option>
            <option value="classification">Classification (Discrete Classes)</option>
            <option value="regression">Regression (Continuous Numeric Target)</option>
          </select>
        </div>

        <div className="xr-field">
          <label htmlFor="model-type-select" className="xr-label">
            Model Family (Optional)
          </label>
          <select
            id="model-type-select"
            value={selectedModelType || ""}
            onChange={(e) => onModelTypeChange && onModelTypeChange(e.target.value || null)}
            disabled={!csvMeta || isSubmitting}
            className="xr-select"
          >
            {(availableModels.length > 0
              ? availableModels
              : [{ id: "", label: "Baseline Default (L2 Logistic / Ridge)" }]
            ).map((m, idx) => (
              <option key={m.id || "default"} value={idx === 0 && !selectedModelType ? "" : m.id}>
                {m.label}
              </option>
            ))}
          </select>
        </div>

        <div className="xr-field">
          <label htmlFor="test-size-select" className="xr-label">
            Holdout Test Split Ratio
          </label>
          <select
            id="test-size-select"
            value={String(testSize)}
            onChange={(e) => onTestSizeChange(Number(e.target.value))}
            disabled={!csvMeta || isSubmitting}
            className="xr-select"
          >
            <option value="0.2">20% Test / 80% Train (Recommended)</option>
            <option value="0.25">25% Test / 75% Train</option>
            <option value="0.3">30% Test / 70% Train</option>
          </select>
        </div>

        <div className="xr-field">
          <label htmlFor="max-predictions-input" className="xr-label">
            Max Returned Test Predictions
          </label>
          <input
            id="max-predictions-input"
            type="number"
            min={1}
            max={100}
            value={maxPredictions}
            onChange={(e) => onMaxPredictionsChange(Number(e.target.value))}
            disabled={!csvMeta || isSubmitting}
            className="xr-input"
          />
        </div>

        {csvMeta && csvMeta.previewRows && csvMeta.previewRows.length > 0 && (
          <div className="xr-field xr-field-full">
            <div className="xr-preview-label">
              Dataset Preview (first {csvMeta.previewRows.length} of{" "}
              {csvMeta.rowCount} rows)
            </div>
            <div className="xr-table-wrap">
              <table className="xr-table xr-table-compact">
                <thead>
                  <tr>
                    {csvMeta.headers.map((col) => (
                      <th
                        key={col}
                        className={col === targetColumn ? "xr-th-target" : ""}
                      >
                        {col}
                        {col === targetColumn ? " (Target)" : ""}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {csvMeta.previewRows.map((row, idx) => (
                    <tr key={idx}>
                      {csvMeta.headers.map((col) => (
                        <td
                          key={col}
                          className={col === targetColumn ? "xr-td-target" : ""}
                        >
                          {row[col] !== "" && row[col] !== undefined ? (
                            row[col]
                          ) : (
                            <em className="xr-muted">null</em>
                          )}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        <div className="xr-actions xr-field-full">
          <button
            type="submit"
            className="xr-btn-primary"
            disabled={!hasReadyDataset || !targetColumn || isSubmitting}
          >
            {isSubmitting
              ? "Training Model & Computing Explanations..."
              : "Run Risk Prediction Pipeline"}
          </button>
          {onOpenBenchmark && (
            <button
              id="xr-open-benchmark-step2-btn"
              type="button"
              className="xr-btn-secondary"
              onClick={onOpenBenchmark}
              disabled={!hasReadyDataset || isSubmitting}
            >
              Compare All 3 Models in Benchmark Studio →
            </button>
          )}
        </div>
      </form>
    </section>
  );
}
