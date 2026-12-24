// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/views/evidence.js
// ║ FUNCTION  Evidence files of a domain: validation against the schema,
// ║           detector outcomes, and the code templates that write each CSV.
// ╚═════════════════════════════════════════════════════════════════════════════
import { h, icon, fmt } from "../dom.js";
import { panel, table, severity, code, empty, tabs, detectionStatus, thresholdList } from "../components.js";
import { domainPicker, runner } from "./common.js";

// *****************************************************************************
// ** RENDERERS
// *****************************************************************************
function validation(r) {
  const rows = r.files.map((f) => ({
    ...f,
    __cls: null,
    status: !f.present ? "missing" : f.missing_required.length ? "incomplete" : (f.invalid_values || f.type_warnings).length ? "invalid values" : "valid",
  }));
  return h("div", { class: "stack" },
    h("div", { class: "row" }, h("span", { class: `pill ${r.ok ? "ok" : "bad"}` }, h("span", { class: "dot" }), r.ok ? "all present files valid" : "problems found: detectors will not read the files marked below"),
      h("span", { class: "muted small" }, `schema v${r.schema_version} · ${fmt.path(r.checkpoints)}`)),
    table([
      { key: "filename", label: "File", render: (f) => h("span", { class: "mono" }, f.filename) },
      { key: "status", label: "Status", render: (f) => h("span", { class: `badge ${f.status === "valid" ? "ro" : "write"}` }, f.status) },
      { key: "missing", label: "Missing columns", render: (f) => f.missing_required.join(", ") || "—" },
      { key: "warn", label: "Invalid values", render: (f) => (f.invalid_values || f.type_warnings).join("; ") || "—" },
      { key: "det", label: "Used by", render: (f) => f.used_by_detectors.join(", ") },
    ], rows),
    r.files.filter((f) => f.suggested_snippet).map((f) => panel(`Fix for ${f.filename}`, "Suggested code", code(f.suggested_snippet))),
    h("details", { class: "acc" }, h("summary", {}, h("b", {}, "Text report")), h("div", { class: "body" }, code(r.report_text || ""))));
}

function detections(r) {
  return h("div", { class: "stack" },
    h("div", { class: "muted small" }, `${r.detected ? r.detected.length : r.n_active} detected from evidence, ${r.reminders ? r.reminders.length : 0} structural reminders, of ${r.detections.length} · ${fmt.path(r.checkpoints)}`),
    table([
      { key: "weakness", label: "Weakness", render: (d) => h("span", { class: "mono" }, d.weakness) },
      { key: "title", label: "Title" },
      { key: "status", label: "Outcome", render: (d) => detectionStatus(d) },
      { key: "evidence", label: "Evidence", render: (d) => (d.structural ? "—" : d.evidence) },
      { key: "severity", label: "Severity", render: (d) => severity(d.active ? d.severity : "") },
      { key: "thresholds", label: "Thresholds", render: (d) => thresholdList(d.thresholds) },
      { key: "summary", label: "Evidence summary", render: (d) => h("span", { class: "mono small" }, Object.keys(d.evidence_summary || {}).length ? JSON.stringify(d.evidence_summary) : "—") },
    ], r.detections));
}

function templates(r) {
  if (!r.files.length) return empty("No evidence files", "Every weakness of this manifest is structural.");
  return h("div", { class: "stack" }, r.files.map((f) => panel(f.filename, f.description,
    h("div", { class: "stack" },
      table([
        { key: "name", label: "Column", render: (c) => h("span", { class: "mono" }, c.name) },
        { key: "type", label: "Type" },
        { key: "required", label: "Required", render: (c) => (c.required ? "yes" : "no") },
        { key: "aliases", label: "Aliases", render: (c) => c.aliases.join(", ") || "—" },
      ], f.columns),
      code(f.snippet)),
    h("span", { class: "muted small" }, `used by ${f.used_by_detectors.join(", ")}`))));
}

// *****************************************************************************
// ** VIEW
// *****************************************************************************
export default {
  id: "evidence",
  label: "Evidence",
  title: "Evidence files",
  subtitle: "Check the CSVs a domain reads, see which detectors fire, and get code that writes them.",
  async render(root) {
    const picker = await domainPicker();
    const block = (label, op, args, render, hint) => {
      const button = h("button", { class: "btn primary", type: "button" }, icon("play"), label);
      const target = h("div", {}, empty("Not run yet", hint, "evidence"));
      const trigger = runner(button, target, op, args, render);
      return { node: h("div", { class: "stack" }, h("div", { class: "row" }, button), target), trigger };
    };
    const sections = [
      { label: "Validate", ...block("Validate files", "validate_evidence", () => picker.value(), validation, "validate_evidence checks presence, required columns and types.") },
      { label: "Detect", ...block("Run detectors", "detect_weaknesses", () => picker.value(), detections, "detect_weaknesses evaluates every detector without searching literature.") },
      { label: "Templates", ...block("Show templates", "evidence_templates", () => ({ domain: picker.value().domain }), templates, "evidence_templates returns code that writes each CSV.") },
    ];
    root.append(h("div", { class: "stack" }, panel(null, null, picker.node),
      tabs(sections.map((s) => ({ label: s.label, render: () => s.node })))));
  },
};
