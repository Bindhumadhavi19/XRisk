/**
 * Indian regional localization utilities for XRisk UI formatting.
 *
 * Applies Indian numbering (`en-IN` grouping, e.g., 1,25,000),
 * Indian Rupee (`INR` / ₹) strictly for genuine INR monetary contexts,
 * `DD-MM-YYYY` dates, and 12-hour `AM/PM` times without altering
 * backend numeric model outputs, risk probabilities, or metric percentages.
 */

export function formatIndianNumber(rawVal, { maxFractionDigits = 4, minFractionDigits = 0 } = {}) {
  if (rawVal === undefined || rawVal === null || rawVal === "") return "N/A";
  const num = Number(rawVal);
  if (!Number.isFinite(num)) return String(rawVal);
  return new Intl.NumberFormat("en-IN", {
    minimumFractionDigits: minFractionDigits,
    maximumFractionDigits: maxFractionDigits,
  }).format(num);
}

export function formatInrCurrency(rawVal, { minimumFractionDigits = 2, maximumFractionDigits = 2 } = {}) {
  if (rawVal === undefined || rawVal === null || rawVal === "") return "N/A";
  const num = Number(rawVal);
  if (!Number.isFinite(num)) return String(rawVal);
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    minimumFractionDigits,
    maximumFractionDigits,
  }).format(num);
}

export function isInrMonetaryUnit(units = "", targetColumn = "") {
  const u = String(units || "").trim().toLowerCase();
  if (u === "inr" || u === "₹" || u === "rs" || u === "rupee" || u === "rupees") {
    return true;
  }
  if (u) {
    return false;
  }
  const col = String(targetColumn || "").trim().toLowerCase();
  return (
    col.endsWith("_inr") ||
    col.includes("_rupee") ||
    col.includes("rupees") ||
    col === "inr"
  );
}

export function formatLocalizedRegressionOutput(rawVal, units = "", targetColumn = "") {
  if (rawVal === undefined || rawVal === null || rawVal === "") return "N/A";
  const num = Number(rawVal);
  if (!Number.isFinite(num)) return String(rawVal);
  if (isInrMonetaryUnit(units, targetColumn)) {
    return formatInrCurrency(num);
  }
  const rounded = Number(num.toFixed(4));
  const formattedNum = formatIndianNumber(rounded, { maxFractionDigits: 4 });
  const cleanUnits = String(units || "").trim();
  return cleanUnits ? `${formattedNum} ${cleanUnits}` : formattedNum;
}

export function formatIndianDate(isoOrDate) {
  if (!isoOrDate) return "Recent";
  try {
    const d = isoOrDate instanceof Date ? isoOrDate : new Date(isoOrDate);
    if (!isNaN(d.getTime())) {
      const dd = String(d.getDate()).padStart(2, "0");
      const mm = String(d.getMonth() + 1).padStart(2, "0");
      const yyyy = String(d.getFullYear());
      return `${dd}-${mm}-${yyyy}`;
    }
  } catch (_e) {}
  return String(isoOrDate);
}

export function formatIndianTime12Hour(isoOrDate) {
  if (!isoOrDate) return "";
  try {
    const d = isoOrDate instanceof Date ? isoOrDate : new Date(isoOrDate);
    if (!isNaN(d.getTime())) {
      const hours24 = d.getHours();
      const period = hours24 >= 12 ? "PM" : "AM";
      const hours12 = hours24 % 12 || 12;
      const hh = String(hours12).padStart(2, "0");
      const min = String(d.getMinutes()).padStart(2, "0");
      return `${hh}:${min} ${period}`;
    }
  } catch (_e) {}
  return "";
}

export function formatIndianDateTime(isoOrDate) {
  if (!isoOrDate) return "Recent";
  try {
    const d = isoOrDate instanceof Date ? isoOrDate : new Date(isoOrDate);
    if (!isNaN(d.getTime())) {
      return `${formatIndianDate(d)}, ${formatIndianTime12Hour(d)}`;
    }
  } catch (_e) {}
  return String(isoOrDate);
}
