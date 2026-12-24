// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/views/audit.js
// ║ FUNCTION  Run one audit cycle (run_audit) with its switches and show the
// ║           detections, cycle metrics and weakness cards it produced.
// ╚═════════════════════════════════════════════════════════════════════════════
import { h, icon, fmt } from "../dom.js";
import { panel, tile, table, severity, weaknessCard, empty, kv, detectionStatus, thresholdList } from "../components.js";
import { getHealth } from "../store.js";
import { domainPicker, runner } from "./common.js";

// *****************************************************************************
// ** RESULT
// *****************************************************************************
function detectionsTable(detections) {
  return table([
    { key: "weakness", label: "Weakness", render: (d) => h("span", { class: "mono" }, d.weakness) },
    { key: "title", label: "Title" },
    { key: "status", label: "Outcome", render: (d) => detectionStatus(d) },
    { key: "evidence", label: "Evidence file", render: (d) => (d.structural ? "—" : h("span", { class: "mono small" }, d.evidence || "—")) },
    { key: "severity", label: "Severity", render: (d) => severity(d.active ? d.severity : "") },
    { key: "thresholds", label: "Thresholds", render: (d) => thresholdList(d.thresholds) },
  ], detections);
}

function renderCycle(report, out) {
  const metrics = report.metrics || {};
  const cards = report.cards || [];
  return h("div", { class: "stack" },
    h("div", { class: "grid grid-tiles" },
      tile("Cycle", fmt.int(report.cycle), report.run_tag, true),
      tile("Detected from evidence", fmt.int(report.detected?.length ?? report.active_weaknesses?.length), `${fmt.int(report.reminders?.length ?? 0)} structural reminders · ${fmt.int(report.detections?.length)} detectors`),
      tile("Papers kept", fmt.int(metrics.n_papers_kept ?? cards.reduce((a, c) => a + (c.n_papers_kept || 0), 0)), report.offline ? "offline corpus" : "online sources"),
      tile("Duration", fmt.ms(out.duration_ms), report.wrote_outputs === false ? "dry run: nothing written" : "outputs appended")),
    panel("Detections", "Every detector of the manifest, active or not.", detectionsTable(report.detections || [])),
    cards.length
      ? h("div", { class: "grid grid-cards" }, cards.map((c) => weaknessCard(c)))
      : panel("Weakness cards", "", empty("No cards", "No weakness was detected and the manifest has no structural reminders.")),
    metrics && Object.keys(metrics).length
      ? h("details", { class: "acc" }, h("summary", {}, h("b", {}, "Cycle metrics"), h("span", { class: "muted small" }, "one row of the meta-log")),
        h("div", { class: "body" }, kv(Object.entries(metrics).map(([k, v]) => [k, typeof v === "object" ? JSON.stringify(v) : String(v)]))))
      : null);
}

// *****************************************************************************
// ** VIEW
// *****************************************************************************
function switchField(label, hint, checked) {
  const input = h("input", { type: "checkbox", checked });
  return { input, node: h("label", { class: "switch" }, input, h("span", { class: "label" }, h("b", {}, label), h("small", {}, hint))) };
}

export default {
  id: "audit",
  label: "Run audit",
  title: "Run an audit cycle",
  subtitle: "Detect, retrieve, rank and record for one domain manifest (operation run_audit).",
  async render(root) {
    const [picker, health] = await Promise.all([domainPicker(), getHealth()]);
    const offline = switchField("Offline", "Replay checkpoints/corpus.jsonl instead of querying the network.", health.default_offline);
    const search = switchField("Search literature", "Off: detectors only, no retrieval.", true);
    const write = switchField("Write outputs", "Off: dry run, nothing is appended under checkpoints/.", true);
    const button = h("button", { class: "btn primary", type: "button" }, icon("play"), "Run cycle");
    const target = h("div", {}, empty("No cycle run yet", "Choose a domain and press Run cycle. Online cycles respect each host's rate limit and can take tens of seconds.", "audit"));
    runner(button, target, "run_audit",
      () => ({ ...picker.value(), offline: offline.input.checked, search: search.input.checked, write_outputs: write.input.checked }),
      renderCycle);
    root.append(h("div", { class: "stack" },
      panel("Cycle settings", "", h("div", { class: "form" }, picker.node,
        h("div", { class: "grid grid-3" }, offline.node, search.node, write.node),
        h("div", { class: "row" }, button))),
      target));
  },
};
