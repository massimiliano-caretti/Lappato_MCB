// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/views/toolkit.js
// ║ FUNCTION  Stand-alone ranking tools: score and rerank a list of papers for
// ║           a query, and flag near-duplicate titles.
// ╚═════════════════════════════════════════════════════════════════════════════
import { h, icon, fmt } from "../dom.js";
import { panel, table, empty } from "../components.js";
import { runner } from "./common.js";

// *****************************************************************************
// ** SAMPLE INPUT (illustrative titles; edit freely)
// *****************************************************************************
const SAMPLE_PAPERS = [
  { title: "On calibration of modern neural networks", year: "2017", cited_by_count: 5000 },
  { title: "Probability calibration of gradient boosted trees", year: "2023" },
  { title: "A survey of graph neural networks", year: "2021" },
];
const SAMPLE_TITLES = ["Attention Is All You Need", "Attention is all you need.", "Attention mechanisms: a survey"];

// *****************************************************************************
// ** TOOLS
// *****************************************************************************
function scoreTool() {
  const query = h("input", { type: "text", value: "probability calibration" });
  const papers = h("textarea", { rows: 8 }, JSON.stringify(SAMPLE_PAPERS, null, 2));
  const reranker = h("select", {}, h("option", { value: "none" }, "none"), h("option", { value: "trigram" }, "trigram"));
  const blend = h("select", {}, h("option", { value: "" }, "(configuration)"), h("option", { value: "additive" }, "additive"), h("option", { value: "rrf" }, "rrf"));
  const button = h("button", { class: "btn primary", type: "button" }, icon("play"), "Score");
  const target = h("div", {}, empty("Not scored yet", "Score = weighted count of query tokens found in the title and in the abstract, plus a recency term and a log-citation term ([scoring] weights)."));
  runner(button, target, "score_papers", () => {
    let list;
    try {
      list = JSON.parse(papers.value);
    } catch (exc) {
      throw new Error(`papers must be a JSON list: ${exc.message}`);
    }
    return { query: query.value, papers: list, reranker: reranker.value, ...(blend.value ? { blend_mode: blend.value } : {}) };
  }, (r) => table([
    { key: "rank", label: "#", num: true, render: (p) => r.papers.indexOf(p) + 1 },
    { key: "title", label: "Title" },
    { key: "year", label: "Year" },
    { key: "lappato_score", label: "Score", num: true, render: (p) => fmt.num(p.lappato_score, 3) },
    ...(r.reranker !== "none" ? [{ key: "lappato_rerank_score", label: "Reranked", num: true, render: (p) => fmt.num(p.lappato_rerank_score, 3) }] : []),
  ], r.papers));
  return panel("Score papers", "Deterministic ranking (score_papers).", h("div", { class: "form" },
    h("label", { class: "field" }, h("span", {}, "Query"), query),
    h("label", { class: "field" }, h("span", {}, "Papers (JSON: title, optional abstract, year, cited_by_count)"), papers),
    h("div", { class: "form-grid" }, h("label", { class: "field" }, h("span", {}, "Reranker"), reranker), h("label", { class: "field" }, h("span", {}, "Blend mode"), blend)),
    h("div", { class: "row" }, button), target));
}

function dedupTool() {
  const titles = h("textarea", { rows: 8 }, SAMPLE_TITLES.join("\n"));
  const tau = h("input", { type: "number", min: "0.05", max: "1", step: "0.05", placeholder: "(configuration)" });
  const button = h("button", { class: "btn primary", type: "button" }, icon("play"), "Check");
  const target = h("div", {}, empty("Not checked yet", "Titles are compared in order; a later title is a duplicate when its trigram Jaccard similarity reaches tau."));
  runner(button, target, "deduplicate_titles", () => ({
    titles: titles.value.split("\n").map((s) => s.trim()).filter(Boolean),
    ...(tau.value ? { tau: Number(tau.value) } : {}),
  }), (r) => h("div", { class: "stack" },
    h("div", { class: "row small muted" }, `tau ${r.tau} · ${r.stats.unique_kept} kept · ${r.stats.duplicates_blocked} duplicates`),
    table([
      { key: "title", label: "Title" },
      { key: "duplicate", label: "", render: (x) => (x.duplicate ? h("span", { class: "badge write" }, "duplicate") : h("span", { class: "badge ro" }, "kept")) },
      { key: "similarity", label: "Similarity", num: true, render: (x) => fmt.num(x.similarity, 3) },
      { key: "matched", label: "Matched", render: (x) => x.matched || "—" },
    ], r.results)));
  return panel("Near-duplicate titles", "Character-trigram Jaccard similarity (deduplicate_titles).", h("div", { class: "form" },
    h("label", { class: "field" }, h("span", {}, "Titles, one per line, in priority order"), titles),
    h("label", { class: "field", style: { maxWidth: "220px" } }, h("span", {}, "tau"), tau),
    h("div", { class: "row" }, button), target));
}

// *****************************************************************************
// ** VIEW
// *****************************************************************************
export default {
  id: "toolkit",
  label: "Ranking tools",
  title: "Ranking tools",
  subtitle: "The scoring and de-duplication steps of a cycle, usable on your own lists.",
  async render(root) {
    root.append(h("div", { class: "grid grid-2" }, scoreTool(), dedupTool()));
  },
};
