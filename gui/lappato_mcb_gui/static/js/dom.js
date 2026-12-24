// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/dom.js
// ║ FUNCTION  DOM construction without HTML strings (all data is inserted as
// ║           text, never parsed as markup), icons, and small formatters.
// ╚═════════════════════════════════════════════════════════════════════════════

// *****************************************************************************
// ** ELEMENT FACTORY
// ** h("div", {class: "x", onClick: fn}, "text", child) — strings become text nodes.
// *****************************************************************************
export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "dataset") Object.assign(el.dataset, value);
    else if (key === "style" && typeof value === "object") Object.assign(el.style, value);
    else if (key.startsWith("on") && typeof value === "function") el.addEventListener(key.slice(2).toLowerCase(), value);
    else if (key === "value") el.value = value;
    else if (key === "checked") el.checked = Boolean(value);
    else if (value === true) el.setAttribute(key, "");
    else el.setAttribute(key, String(value));
  }
  append(el, children);
  return el;
}

export function append(el, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

export function clear(el) {
  while (el.firstChild) el.firstChild.remove();
  return el;
}

// *****************************************************************************
// ** ICONS
// ** Stroke icons drawn for this project (24x24 grid, no external set).
// *****************************************************************************
const ICONS = {
  overview: "M4 4h7v7H4z M13 4h7v4h-7z M13 10h7v10h-7z M4 13h7v7H4z",
  audit: "M12 3l7 3v5c0 4.5-3 8-7 10-4-2-7-5.5-7-10V6z M9 12l2 2 4-4",
  results: "M12 3l9 5-9 5-9-5z M3 13l9 5 9-5 M3 17.5l9 5 9-5",
  manifests: "M6 4h10a3 3 0 0 1 3 3v13H9a3 3 0 0 1-3-3z M6 17a3 3 0 0 1 3-3h10 M10 8h5",
  evidence: "M6 3h8l4 4v14H6z M14 3v4h4 M9 14l2 2 4-4",
  literature: "M11 4a7 7 0 1 0 0 14a7 7 0 1 0 0-14z M20 20l-4-4",
  toolkit: "M4 7h16 M4 12h16 M4 17h16 M8 5v4 M15 10v4 M10 15v4",
  configuration: "M12 9a3 3 0 1 0 0 6a3 3 0 1 0 0-6z M12 2v3 M12 19v3 M2 12h3 M19 12h3 M4.9 4.9l2.1 2.1 M17 17l2.1 2.1 M4.9 19.1L7 17 M17 7l2.1-2.1",
  console: "M4 5h16v14H4z M7 9l3 3-3 3 M12 15h5",
  activity: "M3 12h4l3-7 4 14 3-7h4",
  sun: "M12 8a4 4 0 1 0 0 8a4 4 0 1 0 0-8z M12 2v2 M12 20v2 M2 12h2 M20 12h2 M5 5l1.5 1.5 M17.5 17.5L19 19 M5 19l1.5-1.5 M17.5 6.5L19 5",
  moon: "M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z",
  copy: "M9 9h11v11H9z M5 15H4V4h11v1",
  play: "M7 4l13 8-13 8z",
  check: "M5 12l5 5 9-10",
  alert: "M12 3l10 18H2z M12 10v4 M12 17v.5",
  inbox: "M3 13l3-8h12l3 8v6H3z M3 13h5l1 2h6l1-2h5",
  link: "M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1 M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1",
  file: "M6 3h8l4 4v14H6z M14 3v4h4",
  pause: "M8 5v14 M16 5v14",
};

export function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.8");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", ICONS[name] || ICONS.file);
  svg.append(path);
  return svg;
}

// *****************************************************************************
// ** FORMATTERS
// *****************************************************************************
let homePrefix = "";

/** Paths under this folder are displayed as "~/…" (set from /api/health). */
export function setHome(home) {
  homePrefix = home || "";
}

export const fmt = {
  path: (p) => {
    const text = p === null || p === undefined ? "—" : String(p);
    const under = homePrefix && (text === homePrefix || text.startsWith(`${homePrefix}/`) || text.startsWith(`${homePrefix}\\`));
    return under ? `~${text.slice(homePrefix.length)}` : text;
  },
  int: (n) => (n === null || n === undefined || n === "" ? "—" : Number(n).toLocaleString("en-US")),
  num: (n, d = 2) => (n === null || n === undefined || n === "" || Number.isNaN(Number(n)) ? "—" : Number(n).toFixed(d)),
  pct: (n) => (n === null || n === undefined ? "—" : `${(Number(n) * 100).toFixed(1)}%`),
  ms: (n) => (n === null || n === undefined ? "—" : n < 10 ? `${Number(n).toFixed(1)} ms` : n < 1000 ? `${Math.round(n)} ms` : `${(n / 1000).toFixed(2)} s`),
  time: (iso) => (iso ? new Date(iso).toLocaleTimeString() : "—"),
  label: (id) => String(id).replace(/_/g, " "),
};

export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}
