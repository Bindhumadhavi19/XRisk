import React, { useState } from "react";
import { formatIndianNumber } from "../utils/localeFormatters";

export const ALL_12_SECTORS = [
  "Healthcare",
  "Finance & Banking",
  "Education",
  "Government & Public Services",
  "Cybersecurity",
  "Environment & Climate",
  "Manufacturing & Industry",
  "Agriculture",
  "Transportation & Logistics",
  "Energy",
  "Retail & E-commerce",
  "Other / Custom",
];

export function DatasetLibrary({
  datasets = [],
  isLoading,
  selectedDatasetId,
  onUseDataset,
  onRunDatasetNow,
  onOpenUploadSource,
  onOpenUrlSource,
}) {
  const [selectedSector, setSelectedSector] = useState("All");
  const [selectedTask, setSelectedTask] = useState("All");
  const [selectedOrigin, setSelectedOrigin] = useState("All");
  const [searchQuery, setSearchQuery] = useState("");

  const filtered = datasets.filter((ds) => {
    const matchesSector =
      selectedSector === "All" ||
      ds.sector.toLowerCase() === selectedSector.toLowerCase();
    const matchesTask =
      selectedTask === "All" ||
      ds.task_type.toLowerCase() === selectedTask.toLowerCase();
    const matchesOrigin =
      selectedOrigin === "All" || (ds.origin || "built_in") === selectedOrigin;
    const q = searchQuery.trim().toLowerCase();
    const matchesQuery =
      !q ||
      ds.name.toLowerCase().includes(q) ||
      ds.sector.toLowerCase().includes(q) ||
      ds.description.toLowerCase().includes(q) ||
      ds.target_column.toLowerCase().includes(q);
    return matchesSector && matchesTask && matchesOrigin && matchesQuery;
  });

  return (
    <section className="xr-card" aria-labelledby="library-heading">
      <div className="xr-card-header">
        <div>
          <h2 id="library-heading" className="xr-card-title">
            12-Sector Dataset Explorer &amp; Import Studio
          </h2>
          <p className="xr-card-desc">
            Explore benchmark datasets across all 12 supported domains or import
            custom datasets via local CSV upload or external public URL.
          </p>
        </div>
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          {onOpenUploadSource && (
            <button
              type="button"
              className="xr-btn-primary xr-btn-sm"
              onClick={onOpenUploadSource}
            >
              + Upload Local CSV
            </button>
          )}
          {onOpenUrlSource && (
            <button
              type="button"
              className="xr-btn-secondary xr-btn-sm"
              onClick={onOpenUrlSource}
            >
              + Import from External URL
            </button>
          )}
        </div>
      </div>

      <div
        className="xr-sector-explorer-grid"
        role="tablist"
        aria-label="Filter by 12 sectors"
      >
        <button
          type="button"
          className={`xr-sector-tile ${
            selectedSector === "All" ? "xr-sector-tile-active" : ""
          }`}
          onClick={() => setSelectedSector("All")}
        >
          <div className="xr-sector-tile-name">All 12 Sectors</div>
          <div className="xr-sector-tile-desc">
            {datasets.length} total datasets
          </div>
        </button>
        {ALL_12_SECTORS.map((sec) => {
          const count = datasets.filter((d) => d.sector === sec).length;
          return (
            <button
              key={sec}
              type="button"
              className={`xr-sector-tile ${
                selectedSector === sec ? "xr-sector-tile-active" : ""
              }`}
              onClick={() => setSelectedSector(sec)}
            >
              <div className="xr-sector-tile-name">{sec}</div>
              <div className="xr-sector-tile-desc">
                {count} dataset{count === 1 ? "" : "s"}
              </div>
            </button>
          );
        })}
      </div>

      <div className="xr-library-toolbar">
        <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap" }}>
          <select
            value={selectedTask}
            onChange={(e) => setSelectedTask(e.target.value)}
            className="xr-select"
            aria-label="Filter by task type"
          >
            <option value="All">All Tasks</option>
            <option value="classification">Classification</option>
            <option value="regression">Regression</option>
          </select>

          <select
            value={selectedOrigin}
            onChange={(e) => setSelectedOrigin(e.target.value)}
            className="xr-select"
            aria-label="Filter by dataset origin"
          >
            <option value="All">All Origins</option>
            <option value="built_in">Built-in Synthetic Demo</option>
            <option value="uploaded">User Uploaded CSV</option>
            <option value="external_url">External URL Import</option>
          </select>
        </div>

        <div className="xr-search-box">
          <input
            id="xr-library-search"
            type="search"
            placeholder="Search by sector, name, or target..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="xr-input"
          />
        </div>
      </div>

      {isLoading ? (
        <div className="xr-loading-banner">
          <div className="xr-spinner" />
          <span>Loading 12-sector dataset catalog...</span>
        </div>
      ) : filtered.length === 0 ? (
        <div className="xr-empty-state">
          No datasets match your current filter. Try selecting &ldquo;All 12
          Sectors&rdquo;.
        </div>
      ) : (
        <div className="xr-library-grid">
          {filtered.map((ds) => {
            const isSelected = selectedDatasetId === ds.id;
            const origin = ds.origin || "built_in";
            return (
              <article
                key={ds.id}
                className={`xr-dataset-card ${
                  isSelected ? "xr-dataset-card-active" : ""
                }`}
              >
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
                  <div>
                    <span>Rows:</span> <strong>{formatIndianNumber(ds.row_count, { maxFractionDigits: 0 })}</strong>
                  </div>
                  <div>
                    <span>Columns:</span> <strong>{ds.column_count}</strong>
                  </div>
                  <div>
                    <span>Target:</span> <code>{ds.target_column}</code>
                  </div>
                </div>

                <div className="xr-dataset-provenance">
                  <span
                    className={`xr-origin-badge ${
                      origin === "built_in"
                        ? "xr-origin-builtin"
                        : origin === "external_url"
                        ? "xr-origin-url"
                        : "xr-origin-uploaded"
                    }`}
                  >
                    {origin === "built_in"
                      ? "Built-in Synthetic Demo"
                      : origin === "external_url"
                      ? "External URL Import"
                      : "User Uploaded Dataset"}
                  </span>
                  <span className="xr-license-text">{ds.license}</span>
                </div>

                <div className="xr-dataset-actions">
                  <button
                    type="button"
                    className="xr-btn-secondary xr-btn-sm"
                    onClick={() => onUseDataset(ds.id)}
                  >
                    Use Dataset
                  </button>
                  <button
                    type="button"
                    className="xr-btn-primary xr-btn-sm"
                    onClick={() => onRunDatasetNow(ds)}
                  >
                    Use &amp; Run Prediction
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
