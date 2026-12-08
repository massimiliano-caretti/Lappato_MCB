// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/views/literature.js
// ║ FUNCTION  Free-text search of scholarly sources (online or on the local
// ║           corpus) and of the configured web search sources, with the
// ║           configured sources and corpus statistics.
// ╚═════════════════════════════════════════════════════════════════════════════
import { h, icon, fmt } from "../dom.js";
import { run } from "../api.js";
import { panel, table, paperList, hbars, empty, load, tabs } from "../components.js";
import { getHealth, getSources, prefs } from "../store.js";
import { runner } from "./common.js";

// *****************************************************************************
// ** RESULTS
// *****************************************************************************
function hits(r) {
  const errors = Object.entries(r.errors || {});
  const s = r.stats || {};
  const notes = [
    `${r.hits.length} hits`,
    r.offline ? "local corpus" : "online",
    r.sources.join(", "),
    s.n_merged ? `${fmt.int(s.n_merged)} merged across sources` : null,
    s.n_retracted_removed ? `${fmt.int(s.n_retracted_removed)} retracted removed` : null,
  ].filter(Boolean);
  return h("div", { class: "stack" },
    h("div", { class: "row small muted" }, notes.join(" · ")),
    errors.length ? h("div", { class: "error-box" }, h("span", { class: "code-tag" }, "source_error"),
      errors.map(([source, message]) => h("p", { class: "small" }, h("b", {}, `${source}: `), message)),
      h("p", { class: "hint" }, "The other sources still answered.")) : null,
    r.hits.length ? paperList(r.hits) : empty("No hits", r.offline ? "No corpus row matches the query in its title or abstract; online audits add the papers they keep to the corpus." : "No source returned a hit."));
}

async function corpus() {
  const c = await run("corpus_stats", { project_root: prefs.get("project_root", ".") });
  if (!c.exists) return empty("No corpus yet", `${fmt.path(c.corpus_path)} does not exist. Online audits append to it.`);
  return h("div", { class: "stack" }, h("div", { class: "small muted mono" }, `${fmt.path(c.corpus_path)} · ${fmt.int(c.n_rows)} rows`), hbars(c.by_source));
}

function sourceChips(list, chosen) {
  return h("div", { class: "chips" }, list.map((s) => {
    const chip = h("button", { type: "button", class: `chip${chosen.has(s.name) ? " on" : ""}` }, s.name);
    chip.addEventListener("click", () => {
      chosen.has(s.name) ? chosen.delete(s.name) : chosen.add(s.name);
      chip.classList.toggle("on", chosen.has(s.name));
    });
    return chip;
  }));
}

// *****************************************************************************
// ** SEARCH FORMS
// *****************************************************************************
function literatureForm(sources, health, target) {
  const scholarly = sources.filter((s) => s.enabled && s.kind !== "web");
  const query = h("input", { type: "search", placeholder: "e.g. conformal prediction for time series", value: prefs.get("last_query", "") });
  const chosen = new Set(scholarly.filter((s) => s.general).map((s) => s.name));
  const max = h("input", { type: "number", min: "1", max: "25", value: "5", title: "At most [literature] max_results_per_source (25 by default)" });
  const offline = h("input", { type: "checkbox", checked: health.default_offline });
  const button = h("button", { class: "btn primary", type: "button" }, icon("literature"), "Search");
  const trigger = runner(button, target, "search_literature", () => {
    if (!query.value.trim()) throw new Error("type a query first");
    prefs.set("last_query", query.value);
    return { query: query.value, sources: [...chosen], max_results: Number(max.value) || 5, offline: offline.checked, project_root: prefs.get("project_root", ".") };
  }, hits);
  query.addEventListener("keydown", (e) => e.key === "Enter" && trigger());
  return h("div", { class: "form" },
    h("label", { class: "field" }, h("span", {}, "Query"), query),
    h("div", { class: "field" }, h("span", {}, "Sources"), sourceChips(scholarly, chosen)),
    h("div", { class: "row" },
      h("label", { class: "field", style: { width: "140px" } }, h("span", {}, "Hits per source"), max),
      h("label", { class: "switch", style: { marginTop: "18px" } }, offline, h("span", { class: "label" }, h("b", {}, "Offline"), h("small", {}, "search checkpoints/corpus.jsonl"))),
      h("span", { class: "spacer" }), button));
}

function webForm(sources, target) {
  const web = sources.filter((s) => s.enabled && s.kind === "web");
  if (!web.length) {
    return empty("No web search source enabled",
      "Enable [sources.SearXNG] with the /search URL of a SearXNG instance whose JSON format is on, or [sources.Brave] with an API key, in lappato_mcb.toml or through LAPPATO_MCB__SOURCES__<NAME>__… variables; then restart the GUI.");
  }
  const query = h("input", { type: "search", placeholder: "e.g. probability calibration gradient boosting", value: prefs.get("last_web_query", "") });
  const chosen = new Set(web.map((s) => s.name));
  const max = h("input", { type: "number", min: "1", max: "25", value: "10", title: "At most [literature] max_results_per_source (25 by default)" });
  const button = h("button", { class: "btn primary", type: "button" }, icon("literature"), "Search the web");
  const trigger = runner(button, target, "search_web", () => {
    if (!query.value.trim()) throw new Error("type a query first");
    prefs.set("last_web_query", query.value);
    return { query: query.value, sources: [...chosen], max_results: Number(max.value) || 10 };
  }, hits);
  query.addEventListener("keydown", (e) => e.key === "Enter" && trigger());
  return h("div", { class: "form" },
    h("label", { class: "field" }, h("span", {}, "Query"), query),
    h("div", { class: "field" }, h("span", {}, "Engines"), sourceChips(web, chosen)),
    h("div", { class: "row" },
      h("label", { class: "field", style: { width: "140px" } }, h("span", {}, "Pages per engine"), max),
      h("span", { class: "small muted", style: { marginTop: "18px" } }, "Always online: the web has no local mirror."),
      h("span", { class: "spacer" }), button));
}

// *****************************************************************************
// ** VIEW
// *****************************************************************************
export default {
  id: "literature",
  label: "Literature",
  title: "Literature and web search",
  subtitle: "Query the sources directly, independent of any manifest (search_literature, search_web, list_sources, corpus_stats).",
  async render(root) {
    const [sources, health] = await Promise.all([getSources(), getHealth()]);
    const target = h("div", {}, empty("No search yet", "Online, each host is queried in its own lane with its configured delay; the same work found by several sources is merged."));
    const corpusBox = h("div", {});
    root.append(h("div", { class: "stack" },
      panel("Search", "", tabs([
        { label: "Literature", render: () => literatureForm(sources, health, target) },
        { label: "Web", render: () => webForm(sources, target) },
      ], (i) => prefs.set("search_tab", i), Number(prefs.get("search_tab", 0)) || 0)),
      target,
      h("div", { class: "split", style: { gridTemplateColumns: "minmax(0, 2fr) minmax(0, 1fr)" } },
        panel("Sources", "From the [sources] section of the configuration.", table([
          { key: "name", label: "Name", render: (s) => h("b", {}, s.name) },
          { key: "kind", label: "Kind", render: (s) => (s.kind === "web" ? h("span", { class: "badge net" }, "web") : "scholarly") },
          { key: "lane", label: "Lane (host)", render: (s) => h("span", { class: "mono small" }, s.lane) },
          { key: "delay_s", label: "Delay", num: true, render: (s) => `${s.delay_s} s` },
          { key: "filter", label: "Filter", render: (s) => h("span", { class: "mono small" }, s.filter || "—") },
          { key: "general", label: "Use", render: (s) => (s.enabled ? (s.general ? "general" : "on demand") : "disabled") },
        ], sources)),
        panel("Local corpus", "Papers kept by online audit cycles; offline searches read this file ([corpus] ranking, BM25 by default).", corpusBox))));
    load(corpusBox, corpus);
  },
};
