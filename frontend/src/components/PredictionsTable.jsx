import React from "react";

export function PredictionsTable({ taskType, predictions }) {
  if (!predictions || predictions.length === 0) return null;

  const isClassification = taskType === "classification";

  return (
    <section className="xr-card" aria-labelledby="predictions-table-heading">
      <div className="xr-card-header">
        <div>
          <h2 id="predictions-table-heading" className="xr-card-title">
            4. Test-Set Risk Predictions &amp; Local Feature Drivers
          </h2>
          <p className="xr-card-desc">
            Showing {predictions.length} holdout test instances along with their
            predicted outcomes and top instance-level feature contributions.
          </p>
        </div>
      </div>

      <div className="xr-table-wrap">
        <table className="xr-table">
          <thead>
            <tr>
              <th>Dataset Row #</th>
              <th>{isClassification ? "Predicted Class" : "Predicted Value"}</th>
              <th>{isClassification ? "Actual Class" : "Actual Value"}</th>
              <th>
                {isClassification ? "Class Probabilities" : "Residual (Actual - Pred)"}
              </th>
              <th>Top Local Feature Drivers (Instance Explanation)</th>
            </tr>
          </thead>
          <tbody>
            {predictions.map((item, idx) => {
              const matched =
                isClassification &&
                String(item.predicted_class) === String(item.actual_class);

              return (
                <tr key={`${item.row_index}-${idx}`}>
                  <td>
                    <code>#{item.row_index}</code>
                  </td>
                  <td>
                    <strong className="xr-pred-highlight">
                      {isClassification
                        ? item.predicted_class
                        : item.predicted_value}
                    </strong>
                  </td>
                  <td>
                    {isClassification ? (
                      <span
                        className={`xr-match-tag ${
                          matched ? "xr-match-ok" : "xr-match-diff"
                        }`}
                      >
                        {item.actual_class} {matched ? "✓" : "≠"}
                      </span>
                    ) : (
                      item.actual_value
                    )}
                  </td>
                  <td>
                    {isClassification && item.probabilities ? (
                      <div className="xr-prob-chips">
                        {Object.entries(item.probabilities).map(([cls, prob]) => (
                          <span key={cls} className="xr-chip">
                            {cls}: {(Number(prob) * 100).toFixed(1)}%
                          </span>
                        ))}
                      </div>
                    ) : (
                      <code>{item.residual}</code>
                    )}
                  </td>
                  <td>
                    <div className="xr-factors-list">
                      {(item.top_factors || []).map((f) => (
                        <span
                          key={f.feature}
                          className={`xr-factor-badge ${
                            f.contribution > 0
                              ? "xr-factor-pos"
                              : f.contribution < 0
                              ? "xr-factor-neg"
                              : ""
                          }`}
                        >
                          {f.feature}: {f.contribution > 0 ? "+" : ""}
                          {f.contribution}
                        </span>
                      ))}
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
