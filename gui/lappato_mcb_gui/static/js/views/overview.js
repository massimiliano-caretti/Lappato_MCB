// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/views/overview.js
// ║ FUNCTION  Landing view: what the tool does, the audit cycle as four steps,
// ║           catalogue counters and the domains with recorded runs in the
// ║           sandbox root.
// ╚═════════════════════════════════════════════════════════════════════════════
import { h, fmt } from "../dom.js";
import { run } from "../api.js";
import { panel, tile, table, severity, load, empty } from "../components.js";
import { getCatalogue, getManifests, getSources } from "../store.js";

// *****************************************************************************
// ** STATIC CONTENT
// *****************************************************************************
const STEPS = [
  ["Detect", "Detectors read the evidence CSVs your pipeline writes to checkpoints/ and grade each weakness."],
  ["Retrieve", "Queries go to the configured sources (or to the local corpus offline): weaknesses detected from evidence first, every cycle; structural reminders once per run tag by default. Online, detected weaknesses are then expanded: an OpenAlex semantic query and citation chasing from seed papers (curated method references, else the best keyword hits)."],
  ["Screen and rank", "Works that Crossref or OpenAlex mark as retracted, retraction notices and their copies from other sources are dropped by default; duplicates are removed by identifier (arXiv id, DOI, URL) and by title-trigram similarity; hits containing less than a quarter of the query's words are dropped; the rest is scored."],
  ["Record", "Papers, card history, a Markdown log and a metrics row are appended under checkpoints/, the latest cards are rewritten, and online cycles add their papers to the corpus."],
];

// *****************************************************************************
// ** RECORDED RUNS (latest card of each weakness, per domain)
// *****************************************************************************
async function recordedRuns(manifests) {
  const answers = await Promise.allSettled(manifests.map((m) => run("get_weakness_cards", { domain: m.domain, project_root: "." })));
  const rows = [];
  answers.forEach((answer, i) => {
    if (answer.status !== "fulfilled" || !answer.value.cards?.length) return;
    const cards = answer.value.cards;
    const order = ["critical", "high", "medium", "low", "info"];
    const worst = order.find((s) => cards.some((c) => c.severity === s)) || "";
    rows.push({ domain: manifests[i].domain, n: cards.length, worst, updated: answer.value.updated_at, cycle: Math.max(...cards.map((c) => c.cycle || 0)) });
  });
  if (!rows.length) return empty("No recorded runs here", "Run an audit, or start the GUI with --root pointing at a project that has checkpoints/.");
  return table([
    { key: "domain", label: "Domain", render: (r) => h("a", { href: `#/results/${r.domain}` }, r.domain) },
    { key: "n", label: "Weaknesses with a card", num: true },
    { key: "worst", label: "Highest severity", render: (r) => severity(r.worst) },
    { key: "cycle", label: "Last cycle", num: true },
    { key: "updated", label: "Updated", render: (r) => (r.updated ? r.updated.replace("T", " ") : "—") },
  ], rows);
}

// *****************************************************************************
// ** VIEW
// *****************************************************************************
export default {
  id: "overview",
  label: "Overview",
  title: "Overview",
  subtitle: "Audit an ML pipeline's evidence files and retrieve literature for each weakness found.",
  async render(root) {
    const [catalogue, manifests, sources] = await Promise.all([getCatalogue(), getManifests(), getSources()]);
    const nWeak = manifests.reduce((a, m) => a + m.n_weaknesses, 0);
    const runs = h("div", {});
    root.append(h("div", { class: "stack" },
      h("section", { class: "panel hero" },
        h("h2", {}, "Find methodological weaknesses in a pipeline, with the literature that addresses them."),
        h("p", {}, "LAPPATO_MCB evaluates rule-based detectors on CSV files your training code writes, grades each weakness, and attaches ranked papers from scholarly sources. Every operation of the library's catalogue is reachable from this interface, from the command line and from an MCP client."),
        h("div", { class: "flow" }, STEPS.map(([title, text], i) => h("div", { class: "step" }, h("span", { class: "n" }, `0${i + 1}`), h("b", {}, title), h("span", {}, text)))),
        h("div", { class: "row", style: { marginTop: "18px" } },
          h("a", { class: "btn primary", href: "#/audit" }, "Run an audit"),
          h("a", { class: "btn", href: "#/manifests" }, "Browse manifests"),
          h("a", { class: "btn ghost", href: "#/console" }, "Operation console"))),
      h("div", { class: "grid grid-tiles" },
        tile("Domain manifests", fmt.int(manifests.length), "registered domains", true),
        tile("Weaknesses", fmt.int(nWeak), "across all manifests"),
        tile("Operations", fmt.int(catalogue.length), "shared by GUI, CLI and MCP"),
        tile("Sources", fmt.int(sources.filter((s) => s.enabled).length), sources.filter((s) => s.enabled).map((s) => s.name).join(", "))),
      panel("Recorded runs", "Domains with weakness cards under ./checkpoints of the sandbox root.", runs)));
    load(runs, () => recordedRuns(manifests));
  },
};
