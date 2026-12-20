/**
 * Client-side CSV header and row preview parser.
 * Reads the uploaded file locally so the user can choose the target column
 * before submitting the dataset to the Flask backend.
 */

export function parseCsvLine(line) {
  const values = [];
  let current = "";
  let inQuotes = false;

  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === "," && !inQuotes) {
      values.push(current.trim());
      current = "";
    } else {
      current += ch;
    }
  }
  values.push(current.trim());
  return values;
}

export function extractCsvMetadata(csvText) {
  if (!csvText || !csvText.trim()) {
    throw new Error("The selected CSV file is empty.");
  }

  const cleanText = csvText.replace(/^\uFEFF/, "").trim();
  const lines = cleanText
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  if (lines.length < 2) {
    throw new Error(
      "CSV file must include a header row and at least 10 data rows."
    );
  }

  const headers = parseCsvLine(lines[0]);
  if (headers.length < 2) {
    throw new Error(
      "CSV must contain at least 2 columns (at least 1 feature column and 1 target column)."
    );
  }

  if (headers.some((h) => !h)) {
    throw new Error("CSV header row contains blank column names.");
  }

  const uniqueHeaders = new Set(headers);
  if (uniqueHeaders.size !== headers.length) {
    throw new Error("CSV header row contains duplicate column names.");
  }

  const dataRowCount = lines.length - 1;
  const previewRows = lines.slice(1, 6).map((line) => {
    const cells = parseCsvLine(line);
    const rowObj = {};
    headers.forEach((h, idx) => {
      rowObj[h] = cells[idx] !== undefined ? cells[idx] : "";
    });
    return rowObj;
  });

  return {
    headers,
    rowCount: dataRowCount,
    previewRows,
  };
}
