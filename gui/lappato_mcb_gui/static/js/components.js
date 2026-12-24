// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/components.js
// ║ FUNCTION  Reusable widgets: panels, tiles, bars, tables, code blocks, JSON
// ║           tree, error box, empty state, toasts, weakness cards, papers and
// ║           a run button that reports the operation's latency.
// ╚═════════════════════════════════════════════════════════════════════════════
import { h, icon, fmt, copyText, clear } from "./dom.js";
import { ApiError } from "./api.js";

// *****************************************************************************
// ** LAYOUT
// *****************************************************************************
export function panel(title, subtitle, body, actions = null, cls = "") {
  return h("section", { class: `panel ${cls}` },
    title || actions ? h("header", {}, h("div", {}, title ? h("h2", {}, title) : null, subtitle ? h("p", {}, subtitle) : null), actions) : null,
    body);
}

export function tile(label, value, hint = "", accent = false) {
  return h("div", { class: `panel tile${accent ? " accent" : ""}` },
    h("div", { class: "label" }, label), h("div", { class: "value" }, value), hint ? h("div", { class: "hint" }, hint) : null);
}

export function hbars(counts, { limit = 12 } = {}) {
  const rows = Object.entries(counts || {}).sort((a, b) => b[1] - a[1]).slice(0, limit);
  if (!rows.length) return empty("Nothing to plot", "No values in this run yet.");
  const max = Math.max(...rows.map((r) => r[1]), 1);
  return h("div", { class: "hbars" }, rows.map(([k, v]) =>
    h("div", { class: "hbar", title: `${k}: ${v}` },
      h("span", { class: "small", style: { overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" } }, fmt.label(k)),
      h("div", { class: "bar" }, h("i", { style: { width: `${(100 * v) / max}%` } })),
      h("span", { class: "small mono", style: { textAlign: "right" } }, fmt.int(v)))));
}

export function kv(pairs) {
  return h("dl", { class: "kv" }, pairs.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v === null || v === undefined || v === "" ? "—" : v)]));
}

/** columns: [{key, label, num?, render?(row)}] */
export function table(columns, rows, { emptyText = "No rows." } = {}) {
  if (!rows?.length) return empty(emptyText, "");
  return h("div", { class: "table-wrap" }, h("table", {},
    h("thead", {}, h("tr", {}, columns.map((c) => h("th", {}, c.label)))),
    h("tbody", {}, rows.map((row) => h("tr", { class: row.__cls || null },
      columns.map((c) => h("td", { class: c.num ? "num" : null }, c.render ? c.render(row) : row[c.key] ?? "—")))))));
}

export function tabs(items, onSelect, initial = 0) {
  const bar = h("div", { class: "tabs", role: "tablist" });
  const body = h("div", {});
  const select = (i) => {
    [...bar.children].forEach((b, j) => b.classList.toggle("on", i === j));
    clear(body).append(items[i].render());
    onSelect?.(i);
  };
  items.forEach((item, i) => bar.append(h("button", { type: "button", role: "tab", onClick: () => select(i) }, item.label)));
  select(initial);
  return h("div", {}, bar, body);
}

// *****************************************************************************
// ** CODE AND JSON
// *****************************************************************************
export function code(text) {
  const btn = h("button", { class: "icon-button copy", type: "button", title: "Copy", "aria-label": "Copy" }, icon("copy"));
  btn.addEventListener("click", async () => toast((await copyText(text)) ? "Copied to clipboard" : "Copy failed", true));
  return h("div", { class: "code" }, h("pre", {}, h("code", {}, text)), btn);
}

export function jsonTree(value, key = null, depth = 0) {
  const label = key === null ? null : h("span", { class: "k" }, `${JSON.stringify(key)}: `);
  if (value === null || typeof value !== "object") {
    const cls = value === null ? "z" : typeof value === "string" ? "s" : typeof value === "number" ? "n" : "b";
    const text = typeof value === "string" && value.length > 400 ? `${JSON.stringify(value.slice(0, 400))}…` : JSON.stringify(value);
    return h("div", {}, label, h("span", { class: cls }, text));
  }
  const entries = Array.isArray(value) ? value.map((v, i) => [i, v]) : Object.entries(value);
  const summary = Array.isArray(value) ? `[${entries.length}]` : `{${entries.length}}`;
  const det = h("details", { open: depth < 1 || null },
    h("summary", {}, label, h("span", { class: "z" }, summary)));
  let filled = false;
  const fill = () => {
    if (filled) return;
    filled = true;
    det.append(...entries.slice(0, 500).map(([k, v]) => jsonTree(v, Array.isArray(value) ? null : k, depth + 1)));
    if (entries.length > 500) det.append(h("div", { class: "z" }, `… ${entries.length - 500} more`));
  };
  if (det.open) fill();
  det.addEventListener("toggle", fill);
  return depth === 0 ? h("div", { class: "json" }, det) : det;
}

// *****************************************************************************
// ** FEEDBACK
// *****************************************************************************
export function errorBox(err) {
  const info = err instanceof ApiError ? err.info : { code: "client_error", message: String(err?.message || err) };
  const details = info.details && Object.keys(info.details).length ? h("details", { class: "small" }, h("summary", {}, "Details"), jsonTree(info.details)) : null;
  return h("div", { class: "error-box", role: "alert" },
    h("span", { class: "code-tag" }, info.code),
    h("p", {}, h("b", {}, info.message)),
    info.hint ? h("p", { class: "hint" }, info.hint) : null,
    details);
}

export function empty(title, text, iconName = "inbox") {
  return h("div", { class: "empty" }, icon(iconName), h("b", {}, title), text ? h("div", { class: "small" }, text) : null);
}

export function skeleton(height = 120) {
  return h("div", { class: "skeleton", style: { height: `${height}px` } });
}

export function toast(message, ok = true) {
  const host = document.getElementById("toasts");
  const node = h("div", { class: `toast ${ok ? "ok" : "bad"}` }, message);
  host.append(node);
  setTimeout(() => node.remove(), 3800);
}

/** Run `task` while the button shows a spinner; returns its result or throws. */
export async function busy(button, task) {
  const original = [...button.childNodes];
  button.disabled = true;
  clear(button).append(h("span", { class: "spinner" }), "Running…");
  try {
    return await task();
  } finally {
    button.disabled = false;
    clear(button).append(...original);
  }
}

/** Fill `target` with the async result of `render`, showing skeleton then error. */
export async function load(target, render, height = 140) {
  clear(target).append(skeleton(height));
  try {
    const node = await render();
    clear(target).append(node);
  } catch (exc) {
    clear(target).append(errorBox(exc));
  }
}

// *****************************************************************************
// ** DOMAIN WIDGETS
// *****************************************************************************
export function severity(level) {
  const value = level || "none";
  return h("span", { class: `sev sev-${value}` }, level || "inactive");
}

const RELATIONS = { forward: "cites", backward: "cited by", related: "related to" };

/** How a paper was found: semantic search or a citation link to a seed paper. */
function foundBy(p) {
  const how = p.lappato_found_by || p.found_by;
  if (how === "semantic") return h("span", { class: "badge", title: "Returned by OpenAlex semantic search (ranked by meaning)" }, "semantic");
  if (how === "citation" || p.relation) {
    return h("span", { class: "badge", title: "Found by citation chasing in the OpenAlex graph" },
      `${RELATIONS[p.relation] || "linked to"} ${p.seed || "seed"}`);
  }
  return null;
}

function similarity(p) {
  const value = p.lappato_semantic_similarity ?? p.semantic_similarity;
  return value === undefined || value === null ? null
    : h("span", { class: "badge", title: "Cosine similarity with the installed embedding model" }, `sim ${fmt.num(value)}`);
}

export function paperList(papers) {
  if (!papers?.length) return h("div", { class: "muted small" }, "No papers kept.");
  return h("div", { class: "papers" }, papers.map((p) => {
    const titleNode = p.url ? h("a", { href: p.url, target: "_blank", rel: "noopener noreferrer" }, p.title) : h("span", { class: "t" }, p.title);
    const score = p.lappato_rerank_score ?? p.lappato_score ?? p.score;
    const flags = [
      p.retracted ? h("span", { class: "badge bad", title: p.retraction_source || "" }, "retracted") : null,
      p.retraction_notice_for ? h("span", { class: "badge bad", title: `retracts ${p.retraction_notice_for}` }, "retraction notice") : null,
      p.kind === "web" ? h("span", { class: "badge net" }, "web") : null,
      p.also_in?.length ? h("span", { class: "badge", title: "Also returned by these sources" }, `+ ${p.also_in.join(", ")}`) : null,
      foundBy(p),
      similarity(p),
    ].filter(Boolean);
    const year = p.year && p.year !== "?" ? p.year : null;
    return h("div", { class: "paper" },
      h("div", {}, titleNode, h("div", { class: "meta" }, [p.source, year, p.kind === "web" ? p.venue : null, p.weakness ? fmt.label(p.weakness) : null].filter(Boolean).join(" · "),
        flags.length ? h("span", { class: "flags" }, flags) : null)),
      h("div", { class: "score" }, score !== undefined && score !== null ? `score ${fmt.num(score)}` : Number(p.cited_by_count) > 0 ? `${fmt.int(p.cited_by_count)} cit.` : ""));
  }));
}

function bulletList(title, items) {
  if (!items?.length) return null;
  return h("div", {}, h("div", { class: "section-title" }, title), h("ul", {}, items.map((x) => h("li", {}, x))));
}

/** Weakness card as written by the auditor (or a manifest weakness when `card.id`). */
const STATUS_LABELS = {
  detected: "detected", passed: "passed", absent: "evidence absent", invalid_input: "invalid input",
  insufficient: "insufficient evidence", error: "detector error", reminder: "structural reminder",
};

export function detectionStatus(d) {
  const status = d.status || (d.structural ? "reminder" : d.error ? "error" : !d.evidence_present ? "absent" : d.active ? "detected" : "passed");
  const why = (d.input_problems || []).join("; ") || d.error || "";
  return h("span", { class: `badge ${status === "detected" ? "write" : ""}`, title: why }, STATUS_LABELS[status] || status);
}

/** Thresholds a detector compared with: `name = value`, unsourced ones marked. */
export function thresholdList(thresholds) {
  const entries = Object.entries(thresholds || {});
  if (!entries.length) return "—";
  return h("span", { class: "small" }, entries.map(([name, t], i) => h("span", {
    title: t.kind === "unsourced" ? "No stated source: chosen by the manifest author" : `${t.kind}: ${t.source}`,
  }, i ? "; " : "", h("span", { class: "mono" }, `${name} = ${t.value}`),
  t.kind === "unsourced" ? h("span", { class: "muted" }, " (no stated source)") : h("span", { class: "muted" }, ` (${t.kind})`),
  t.overridden ? h("span", { class: "muted" }, `, default ${t.default}`) : null)));
}

/** Curated method references: published work on the weakness, not harvested. */
export function referenceList(references) {
  if (!references?.length) return null;
  return h("div", {}, h("div", { class: "section-title", title: "Curated with the manifest; identifiers checked against Crossref or arXiv. Not harvested by the search." }, "Method references"),
    h("ul", { class: "small" }, references.map((r) => {
      const id = r.doi ? `https://doi.org/${r.doi}` : r.arxiv ? `https://arxiv.org/abs/${r.arxiv}` : "";
      const label = `${r.authors} (${r.year}). ${r.title}.`;
      return h("li", {}, id ? h("a", { href: id, target: "_blank", rel: "noopener noreferrer" }, label) : label,
        r.venue ? h("span", { class: "muted" }, ` ${r.venue}.`) : null,
        r.supports ? h("div", { class: "muted" }, r.supports) : null);
    })));
}

export function weaknessCard(card, { showPapers = true } = {}) {
  const level = card.severity || "";
  const node = h("article", { class: "panel wcard", style: { "--sev-c": level ? `var(--sev-${level})` : "var(--text-3)" } },
    h("div", { class: "row" }, severity(level),
      card.status === "reminder" ? h("span", { class: "badge", title: "Structural reminder: no evidence file, not measured" }, "reminder") : null,
      card.maturity === "experimental" && card.status !== "reminder" ? h("span", { class: "badge", title: "Experimental manifest: detector not validated against control cases; verify by hand" }, "experimental") : null,
      card.severity_changed ? h("span", { class: "badge" }, `was ${card.previous_severity || "inactive"}`) : null,
      h("span", { class: "spacer" }),
      card.cycle !== undefined ? h("span", { class: "muted small" }, `cycle ${card.cycle}`) : null),
    h("div", {}, h("h3", {}, card.title), h("div", { class: "id" }, card.weakness || card.id)),
    card.why_it_matters ? h("div", { class: "small" }, card.why_it_matters) : null,
    card.transplant ? h("div", { class: "transplant" }, h("b", {}, "Suggested change: "), card.transplant) : null,
    bulletList("Next checks", card.next_checks),
    bulletList("Success criteria", card.success_criteria),
    card.thresholds && Object.keys(card.thresholds).length ? h("div", { class: "small" }, h("b", {}, "Thresholds: "), thresholdList(card.thresholds)) : null,
    referenceList(card.method_references));
  if (card.raw_hits_by_source && Object.keys(card.raw_hits_by_source).length) {
    node.append(h("div", { class: "row small muted" },
      `${fmt.int(card.n_papers_kept)} papers kept from ${fmt.int(card.n_raw_hits)} hits`,
      Object.entries(card.raw_hits_by_source).map(([s, n]) => h("span", { class: "badge" }, `${s} ${n}`))));
  }
  if (card.searched === false && card.literature_from_cycle !== undefined) {
    node.append(h("div", { class: "small muted" }, `Not searched again this cycle (reminder_search = "once"); papers below are from cycle ${card.literature_from_cycle}.`));
  }
  if (card.expansion) {
    const e = card.expansion;
    const kept = e.papers_kept || {};
    node.append(h("div", { class: "small muted" },
      `Expansion: ${e.requests} request(s) this cycle${e.skipped_as_done ? `, ${e.skipped_as_done} already done` : ""}${e.failed ? `, ${e.failed} failed` : ""}; papers kept by keyword ${kept.keyword || 0}, semantic ${kept.semantic || 0}, citation ${kept.citation || 0}.`));
  }
  if (showPapers && card.top_papers?.length) {
    node.append(h("div", {}, h("div", { class: "section-title" }, "Top papers (harvested)"), paperList(card.top_papers.slice(0, 5))));
  }
  // Papers found by meaning rank low on the local score, which counts shared words: list them apart.
  const byMeaning = [...(card.top_papers || []).slice(5).filter((p) => p.found_by === "semantic"),
    ...(card.expansion?.semantic_papers || [])];
  if (showPapers && byMeaning.length) {
    node.append(h("div", {}, h("div", { class: "section-title", title: "OpenAlex semantic search; below the top papers because the local score counts shared words" }, "Found by meaning"), paperList(byMeaning)));
  }
  return node;
}
