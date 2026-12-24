// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/views/literature.js
// ║ FUNCTION  Free-text search of scholarly sources (online or on the local
// ║           corpus), citation chasing from a seed paper, web search, the
// ║           configured sources, credits used, corpus statistics and the
// ║           optional embedding models.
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
    (r.sources || []).join(", "),
    r.seed ? `seed ${r.seed} (${(r.directions || []).join(", ")})` : null,
    s.n_merged ? `${fmt.int(s.n_merged)} merged across sources` : null,
    s.n_retracted_removed ? `${fmt.int(s.n_retracted_removed)} retracted removed` : null,
    s.n_off_query_removed ? `${fmt.int(s.n_off_query_removed)} removed by the ${s.gate || "relevance"} gate` : null,
    s.credits_used ? `${fmt.int(s.credits_used)} credits` : null,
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
  return h("div", { class: "stack" }, h("div", { class: "small muted mono", style: { overflowWrap: "anywhere" } }, `${fmt.path(c.corpus_path)} · ${fmt.int(c.n_rows)} rows`), hbars(c.by_source));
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
  const scholarly = sources.filter((s) => s.enabled && s.kind !== "web" && s.adapter !== "openalex_citations");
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

function relatedForm(health, target) {
  const seed = h("input", { type: "search", placeholder: "DOI, arXiv id (arxiv:1706.04599) or OpenAlex id (W2626967530)", value: prefs.get("last_seed", "") });
  const query = h("input", { type: "search", placeholder: "optional: rank and gate the works with this text" });
  const chosen = new Set(["forward", "backward", "related"]);
  const directions = sourceChips([{ name: "forward" }, { name: "backward" }, { name: "related" }], chosen);
  const max = h("input", { type: "number", min: "1", max: "100", value: "10" });
  const offline = h("input", { type: "checkbox", checked: health.default_offline });
  const button = h("button", { class: "btn primary", type: "button" }, icon("literature"), "Find related");
  const trigger = runner(button, target, "find_related_literature", () => {
    if (!seed.value.trim()) throw new Error("type a seed paper first");
    prefs.set("last_seed", seed.value);
    return { seed: seed.value.trim(), directions: [...chosen], max_results: Number(max.value) || 10,
      query: query.value.trim() || null, offline: offline.checked, project_root: prefs.get("project_root", ".") };
  }, hits);
  seed.addEventListener("keydown", (e) => e.key === "Enter" && trigger());
  return h("div", { class: "form" },
    h("label", { class: "field" }, h("span", {}, "Seed paper"), seed),
    h("div", { class: "field" }, h("span", {}, "Directions"), directions,
      h("span", { class: "hint" }, "forward: works citing the seed · backward: works it cites · related: works OpenAlex lists as related. One OpenAlex credit per direction.")),
    h("label", { class: "field" }, h("span", {}, "Query"), query),
    h("div", { class: "row" },
      h("label", { class: "field", style: { width: "140px" } }, h("span", {}, "Works per direction"), max),
      h("label", { class: "switch", style: { marginTop: "18px" } }, offline, h("span", { class: "label" }, h("b", {}, "Offline"), h("small", {}, "works recorded by earlier audits"))),
      h("span", { class: "spacer" }), button));
}

async function usage() {
  const u = await run("source_usage", {});
  const hosts = Object.entries(u.hosts || {});
  const keys = Object.entries(u.api_keys || {}).filter(([name]) => name.startsWith("OpenAlex"));
  const keyNote = keys.some(([, has]) => has) ? "An OpenAlex API key is configured."
    : "No OpenAlex API key: the daily budget (1,000 credits) is shared by every client behind this IP address. A free key has 10,000 of its own: [sources.OpenAlex] api_key.";
  if (!hosts.length) return h("div", { class: "stack" }, empty("No charged request yet", "Credits appear after the first online request to a service that reports them (OpenAlex)."), h("p", { class: "hint" }, keyNote));
  return h("div", { class: "stack" }, table([
    { key: "host", label: "Host", render: (r) => h("span", { class: "mono small" }, r.host) },
    { key: "credits_used", label: "Used here", num: true, render: (r) => fmt.int(r.credits_used) },
    { key: "remaining", label: "Left today", num: true, render: (r) => (r.remaining === null ? "—" : `${fmt.int(r.remaining)} / ${fmt.int(r.limit)}`) },
    { key: "reset_s", label: "Refills in", num: true, render: (r) => (r.reset_s ? `${(r.reset_s / 3600).toFixed(1)} h` : "—") },
  ], hosts.map(([host, x]) => ({ host, ...x }))), h("p", { class: "hint" }, keyNote));
}

async function models(box) {
  const m = await run("list_models", {});
  const rows = m.models.map((x) => ({ ...x, active: x.name === m.active }));
  return h("div", { class: "stack" },
    h("div", { class: "small muted" }, `Folder: ${fmt.path(m.models_dir)} · configured: ${m.configured || "none"} · in use when a feature asks: ${m.active || "none"}`),
    m.problem ? h("div", { class: "error-box" }, m.problem) : null,
    table([
      { key: "name", label: "Model", render: (x) => h("b", { title: x.description }, x.name) },
      { key: "parameters", label: "Parameters", num: true, render: (x) => `${(x.parameters / 1e6).toFixed(1)} M` },
      { key: "download_bytes", label: "Download", num: true, render: (x) => `${(x.download_bytes / 1e6).toFixed(0)} MB` },
      { key: "installed", label: "", render: (x) => {
        const action = x.installed ? "remove_model" : "download_model";
        const button = h("button", { class: "btn", type: "button" }, x.installed ? "Remove" : "Download");
        button.addEventListener("click", async () => {
          button.disabled = true;
          button.textContent = x.installed ? "Removing…" : "Downloading…";
          try { await run(action, { model: x.name }); } finally { load(box, () => models(box)); }
        });
        return button;
      } },
    ], rows),
    h("p", { class: "hint" }, "Downloaded only on request, checked against pinned SHA-256. Used only by the features that ask for one: screening.gate = semantic or both, semantic.rerank, corpus.ranking = hybrid, the semantic and hybrid ranks of a search. Static embeddings ignore context (camera and classifier \"calibration\" look alike), so the lexical gate stays the default."));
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
  subtitle: "Query the sources directly, independent of any manifest (search_literature, find_related_literature, search_web, list_sources, source_usage, corpus_stats, list_models).",
  async render(root) {
    const [sources, health] = await Promise.all([getSources(), getHealth()]);
    const target = h("div", {}, empty("No search yet", "Online, each host is queried in its own lane with its configured delay; the same work found by several sources is merged."));
    const corpusBox = h("div", {});
    const usageBox = h("div", {});
    const modelsBox = h("div", {});
    root.append(h("div", { class: "stack" },
      panel("Search", "", tabs([
        { label: "Literature", render: () => literatureForm(sources, health, target) },
        { label: "Related papers", render: () => relatedForm(health, target) },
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
        panel("Local corpus", "Papers kept by online audit cycles; offline searches read this file ([corpus] ranking, BM25 by default).", corpusBox)),
      h("div", { class: "split", style: { gridTemplateColumns: "minmax(0, 1fr) minmax(0, 1fr)" } },
        panel("Credits", "As reported by the services to this process (source_usage).", usageBox),
        panel("Embedding models", "Optional, small static models read without extra packages (list_models).", modelsBox))));
    load(corpusBox, corpus);
    load(usageBox, usage);
    load(modelsBox, () => models(modelsBox));
  },
};
