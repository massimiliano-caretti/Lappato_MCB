// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/views/activity.js
// ║ FUNCTION  Live view of the library's structured log records (spans with
// ║           their latency, warnings, errors), polled from the server.
// ╚═════════════════════════════════════════════════════════════════════════════
import { h, icon, fmt, clear } from "../dom.js";
import { activity } from "../api.js";
import { panel, empty, errorBox } from "../components.js";

const POLL_MS = 1500;
const MAX_ROWS = 600;
const BASE_KEYS = new Set(["seq", "ts", "level", "logger", "message", "span", "duration_ms", "status", "event"]);

// *****************************************************************************
// ** ROWS
// *****************************************************************************
function extras(record) {
  const pairs = Object.entries(record).filter(([k]) => !BASE_KEYS.has(k));
  return pairs.length ? pairs.map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : v}`).join("  ") : "";
}

function row(r) {
  return h("tr", { class: "activity-row" },
    h("td", { class: "mono" }, fmt.time(r.ts)),
    h("td", {}, h("span", { class: `lvl lvl-${r.level}` }, r.level)),
    h("td", { class: "mono small" }, r.logger),
    h("td", {}, r.span ? h("b", { class: "mono" }, r.span) : null, r.span && r.message !== r.span ? ` ${r.message}` : r.span ? null : r.message,
      h("div", { class: "mono small muted" }, extras(r))),
    h("td", { class: "num mono" }, r.duration_ms !== undefined ? fmt.ms(r.duration_ms) : ""),
    h("td", {}, r.status ? h("span", { class: `badge ${r.status === "ok" ? "ro" : "write"}` }, r.status) : ""));
}

// *****************************************************************************
// ** VIEW
// *****************************************************************************
export default {
  id: "activity",
  label: "Activity",
  title: "Activity",
  subtitle: "Structured log records of this server, newest first (level set by [activity] level).",
  async render(root) {
    let after = 0;
    let paused = false;
    let timer = null;
    const body = h("tbody", {});
    const status = h("div", {});
    const levelFilter = h("select", { style: { width: "auto" }, "aria-label": "Minimum level" }, ["ALL", "INFO", "WARNING", "ERROR"].map((l) => h("option", { value: l }, l)));
    const pause = h("button", { class: "btn", type: "button" }, icon("pause"), "Pause");
    pause.addEventListener("click", () => {
      paused = !paused;
      clear(pause).append(icon(paused ? "play" : "pause"), paused ? "Resume" : "Pause");
    });
    const rank = { DEBUG: 0, INFO: 1, WARNING: 2, ERROR: 3, CRITICAL: 4 };
    const visible = (r) => levelFilter.value === "ALL" || rank[r.level] >= rank[levelFilter.value];
    const tableNode = h("div", { class: "table-wrap" }, h("table", {},
      h("thead", {}, h("tr", {}, ["Time", "Level", "Logger", "Message", "Latency", "Status"].map((t) => h("th", {}, t)))), body));
    const placeholder = empty("No records yet", "Run an operation from any view; its spans appear here.", "activity");
    const poll = async () => {
      if (!paused) {
        try {
          const records = await activity(after, 300);
          clear(status);
          for (const r of records) {
            after = Math.max(after, r.seq);
            if (visible(r)) body.prepend(row(r));
          }
          while (body.children.length > MAX_ROWS) body.lastChild.remove();
          placeholder.style.display = body.children.length ? "none" : "";
        } catch (exc) {
          clear(status).append(errorBox(exc));
        }
      }
      timer = setTimeout(poll, POLL_MS);
    };
    levelFilter.addEventListener("change", () => { clear(body); after = 0; });
    root.append(panel("Log records", `Polled every ${POLL_MS / 1000} s; the server keeps the latest records in memory.`,
      h("div", { class: "stack" }, status, tableNode, placeholder),
      h("div", { class: "row", style: { flexWrap: "nowrap" } }, levelFilter, pause)));
    poll();
    return () => clearTimeout(timer);
  },
};
