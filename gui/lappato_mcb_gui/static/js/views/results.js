// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/views/results.js
// ║ FUNCTION  Past runs of a domain: latest weakness cards, run summary
// ║           (papers, cycles, severities) and the PDF report builder.
// ╚═════════════════════════════════════════════════════════════════════════════
import { h, icon, fmt, clear } from "../dom.js";
import { run } from "../api.js";
import { panel, tile, hbars, weaknessCard, empty, paperList, load, kv } from "../components.js";
import { domainPicker, runner } from "./common.js";

// *****************************************************************************
// ** SECTIONS
// *****************************************************************************
async function cardsSection(args) {
  const out = await run("get_weakness_cards", args);
  if (!out.cards.length) return empty("No weakness cards", `No cards for ${args.domain} under ${args.project_root}/checkpoints.`);
  const order = { critical: 0, high: 1, medium: 2, low: 3, info: 4 };
  const cards = [...out.cards].sort((a, b) => (order[a.severity] ?? 9) - (order[b.severity] ?? 9));
  return h("div", { class: "stack" },
    h("div", { class: "muted small" }, `Latest card of each weakness · updated ${out.updated_at ? out.updated_at.replace("T", " ") : "—"}`),
    h("div", { class: "grid grid-cards" }, cards.map((c) => weaknessCard(c))));
}

function cumulative(points) {
  if (!points?.length) return empty("No cycles", "");
  const max = Math.max(...points.map((p) => p[1]), 1);
  return h("div", { class: "hbars" }, points.map(([cycle, n]) =>
    h("div", { class: "hbar" }, h("span", { class: "small" }, `cycle ${cycle}`),
      h("div", { class: "bar" }, h("i", { style: { width: `${(100 * n) / max}%` } })), h("span", { class: "small mono" }, fmt.int(n)))));
}

async function summarySection(args) {
  const s = await run("summarise_run", args);
  if (!s.cycles.n_cycles) return empty("No cycles recorded", `Nothing in the meta-log for ${args.domain}.`);
  const c = s.cycles;
  return h("div", { class: "stack" },
    h("div", { class: "grid grid-tiles" },
      tile("Cycles", fmt.int(c.n_cycles), `${fmt.int(c.total_queries)} queries`, true),
      tile("Papers", fmt.int(s.papers.n_total), `${fmt.int(c.total_raw_hits)} raw hits`),
      tile("High or critical", fmt.int(s.cards.n_high_or_critical), `${fmt.int(s.cards.n_cards)} cards`),
      tile("First paper", c.first_paper_sec_median === null ? "—" : `${fmt.num(c.first_paper_sec_median)} s`, "median per cycle"),
      tile("Cycle wall time", c.wall_seconds_median === null ? "—" : `${fmt.num(c.wall_seconds_median, 1)} s`, "median"),
      tile("HTTP errors", fmt.int(c.total_http_errors), `dedup id ${fmt.pct(c.dedup_rate_id)} · fp ${fmt.pct(c.dedup_rate_fp)}`)),
    h("div", { class: "grid grid-3" },
      panel("Papers by source", "", hbars(s.papers.by_source)),
      panel("Papers by year", "", hbars(s.papers.by_year)),
      panel("Cards by severity", "", hbars(s.cards.by_severity))),
    h("div", { class: "grid grid-2" },
      panel("Papers by weakness", "", hbars(s.papers.by_weakness)),
      panel("Cumulative papers", "distinct papers after each cycle", cumulative(s.cumulative_by_cycle))),
    panel("Most cited papers", "", paperList(s.top_papers)));
}

function reportSection(args) {
  const button = h("button", { class: "btn primary", type: "button" }, icon("file"), "Build PDF report");
  const target = h("div", {});
  runner(button, target, "build_report", args, (r) =>
    h("div", { class: "stack" }, kv([["file", fmt.path(r.path)], ["size", `${fmt.int(r.bytes)} bytes`], ["run tag", r.run_tag]])));
  return h("div", { class: "stack" },
    h("p", { class: "small muted" }, "Writes checkpoints/<run_tag>_report.pdf from the run's files. Needs the optional 'reports' extra (matplotlib)."),
    h("div", { class: "row" }, button), target);
}

// *****************************************************************************
// ** VIEW
// *****************************************************************************
export default {
  id: "results",
  label: "Results",
  title: "Results of past runs",
  subtitle: "Weakness cards, run summary and PDF report of a domain (get_weakness_cards, summarise_run, build_report).",
  async render(root, param) {
    const body = h("div", {});
    let section = 0;
    const show = () => {
      const args = picker.value();
      clear(body);
      const host = h("div", {});
      body.append(host);
      if (section === 0) load(host, () => cardsSection(args), 260);
      else if (section === 1) load(host, () => summarySection(args), 260);
      else host.append(reportSection(() => picker.value()));
    };
    const picker = await domainPicker({ onChange: show });
    if (param) picker.select(param);
    const tabsBar = h("div", { class: "tabs" }, ["Weakness cards", "Summary", "Report"].map((label, i) =>
      h("button", { type: "button", class: i === 0 ? "on" : null, onClick: (e) => {
        section = i;
        [...tabsBar.children].forEach((b) => b.classList.toggle("on", b === e.currentTarget));
        show();
      } }, label)));
    root.append(h("div", { class: "stack" }, panel(null, null, picker.node), h("div", {}, tabsBar, body)));
    show();
  },
};
