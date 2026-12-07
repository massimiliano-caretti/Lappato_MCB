// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/views/literature.js
// ║ FUNCTION  Free-text literature search (online or on the local corpus),
// ║           the configured sources and corpus statistics.
// ╚═════════════════════════════════════════════════════════════════════════════
import { h, icon, fmt } from "../dom.js";
import { run } from "../api.js";
import { panel, table, paperList, hbars, empty, load } from "../components.js";
import { getHealth, getSources, prefs } from "../store.js";
import { runner } from "./common.js";

// *****************************************************************************
// ** RESULTS
// *****************************************************************************
function hits(r) {
  const errors = Object.entries(r.errors || {});
  return h("div", { class: "stack" },
    h("div", { class: "row small muted" }, `${r.hits.length} hits · ${r.offline ? "local corpus" : "online"} · ${r.sources.join(", ")}`),
    errors.length ? h("div", { class: "error-box" }, h("span", { class: "code-tag" }, "source_error"),
      errors.map(([source, message]) => h("p", { class: "small" }, h("b", {}, `${source}: `), message)),
      h("p", { class: "hint" }, "The other sources still answered.")) : null,
    r.hits.length ? paperList(r.hits) : empty("No hits", r.offline ? "The corpus has no matching titles; run online audits or searches to grow it." : "No source returned a hit."));
}

async function corpus() {
  const c = await run("corpus_stats", { project_root: prefs.get("project_root", ".") });
  if (!c.exists) return empty("No corpus yet", `${fmt.path(c.corpus_path)} does not exist. Online audits append to it.`);
  return h("div", { class: "stack" }, h("div", { class: "small muted mono" }, `${fmt.path(c.corpus_path)} · ${fmt.int(c.n_rows)} rows`), hbars(c.by_source));
}

// *****************************************************************************
// ** VIEW
// *****************************************************************************
export default {
  id: "literature",
  label: "Literature",
  title: "Literature search",
  subtitle: "Query the sources directly, independent of any manifest (search_literature, list_sources, corpus_stats).",
  async render(root) {
    const [sources, health] = await Promise.all([getSources(), getHealth()]);
    const query = h("input", { type: "search", placeholder: "e.g. conformal prediction for time series", value: prefs.get("last_query", "") });
    const chosen = new Set(sources.filter((s) => s.enabled && s.general).map((s) => s.name));
    const chips = h("div", { class: "chips" }, sources.filter((s) => s.enabled).map((s) => {
      const chip = h("button", { type: "button", class: `chip${chosen.has(s.name) ? " on" : ""}` }, s.name);
      chip.addEventListener("click", () => {
        chosen.has(s.name) ? chosen.delete(s.name) : chosen.add(s.name);
        chip.classList.toggle("on", chosen.has(s.name));
      });
      return chip;
    }));
    const max = h("input", { type: "number", min: "1", max: "50", value: "5" });
    const offline = h("input", { type: "checkbox", checked: health.default_offline });
    const button = h("button", { class: "btn primary", type: "button" }, icon("literature"), "Search");
    const target = h("div", {}, empty("No search yet", "Online, each host is queried in its own lane with its configured delay."));
    const trigger = runner(button, target, "search_literature", () => {
      if (!query.value.trim()) throw new Error("type a query first");
      prefs.set("last_query", query.value);
      return { query: query.value, sources: [...chosen], max_results: Number(max.value) || 5, offline: offline.checked, project_root: prefs.get("project_root", ".") };
    }, hits);
    query.addEventListener("keydown", (e) => e.key === "Enter" && trigger());
    const corpusBox = h("div", {});
    root.append(h("div", { class: "stack" },
      panel("Search", "", h("div", { class: "form" },
        h("label", { class: "field" }, h("span", {}, "Query"), query),
        h("div", { class: "field" }, h("span", {}, "Sources"), chips),
        h("div", { class: "row" },
          h("label", { class: "field", style: { width: "140px" } }, h("span", {}, "Hits per source"), max),
          h("label", { class: "switch", style: { marginTop: "18px" } }, offline, h("span", { class: "label" }, h("b", {}, "Offline"), h("small", {}, "search checkpoints/corpus.jsonl"))),
          h("span", { class: "spacer" }), button))),
      target,
      h("div", { class: "split", style: { gridTemplateColumns: "minmax(0, 2fr) minmax(0, 1fr)" } },
        panel("Sources", "From the [sources] section of the configuration.", table([
          { key: "name", label: "Name", render: (s) => h("b", {}, s.name) },
          { key: "lane", label: "Lane (host)", render: (s) => h("span", { class: "mono small" }, s.lane) },
          { key: "delay_s", label: "Delay", num: true, render: (s) => `${s.delay_s} s` },
          { key: "filter", label: "Filter", render: (s) => h("span", { class: "mono small" }, s.filter || "—") },
          { key: "general", label: "Use", render: (s) => (s.enabled ? (s.general ? "general" : "on demand") : "disabled") },
        ], sources)),
        panel("Local corpus", "Hits recorded by online cycles; offline mode searches this file.", corpusBox))));
    load(corpusBox, corpus);
  },
};
