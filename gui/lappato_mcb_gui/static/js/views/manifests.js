// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/views/manifests.js
// ║ FUNCTION  Browse the domain manifests: their weaknesses (evidence, queries,
// ║           sources, remediation) and detector thresholds with overrides.
// ╚═════════════════════════════════════════════════════════════════════════════
import { h, clear } from "../dom.js";
import { run } from "../api.js";
import { panel, table, load, referenceList } from "../components.js";
import { getManifests, prefs } from "../store.js";

// *****************************************************************************
// ** DETAIL
// *****************************************************************************
function list(title, items) {
  return items?.length ? h("div", {}, h("div", { class: "section-title" }, title), h("ul", {}, items.map((x) => h("li", {}, x)))) : null;
}

function weaknessItem(w) {
  return h("details", { class: "acc" },
    h("summary", {}, h("span", { class: "badge" }, w.structural ? "structural" : w.composite ? "composite" : "evidence"), h("b", {}, w.title), h("span", { class: "spacer" }), h("span", { class: "mono small muted" }, w.id)),
    h("div", { class: "body wcard", style: { padding: "14px" } },
      w.why_it_matters ? h("div", { class: "small" }, w.why_it_matters) : null,
      w.evidence_file ? h("div", { class: "small" }, "Evidence file: ", h("code", {}, w.evidence_file)) : h("div", { class: "small muted" }, "Structural: active whenever the manifest is used (no evidence file)."),
      h("div", { class: "row" }, h("span", { class: "small muted" }, "Sources:"), (w.sources || []).map((s) => h("span", { class: "badge" }, s))),
      list("Query templates", w.query_templates),
      w.transplant ? h("div", { class: "transplant" }, h("b", {}, "Suggested change: "), w.transplant) : null,
      list("Next checks", w.next_checks),
      list("Success criteria", w.success_criteria),
      referenceList(w.method_references)));
}

const MATURITY = {
  reviewed: "Every evidence detector checked against a positive and a negative control case.",
  experimental: "Schema and static checks only: detectors not validated against control cases. Verify findings by hand.",
};

function maturityBadge(level) {
  return level ? h("span", { class: `badge ${level === "reviewed" ? "write" : ""}`, title: MATURITY[level] || "" }, level) : null;
}

async function detail(domain) {
  const [m, t] = await Promise.all([run("describe_manifest", { domain }), run("get_thresholds", { domain })]);
  return h("div", { class: "stack" },
    panel(`${m.domain}`, `run tag ${m.run_tag} · ${m.weaknesses.length} weaknesses · ${m.maturity}`, h("div", { class: "stack" },
      h("div", { class: "row small" }, maturityBadge(m.maturity), h("span", { class: "muted" }, MATURITY[m.maturity] || "")),
      m.weaknesses.map(weaknessItem)),
      h("div", { class: "row" }, h("a", { class: "btn", href: "#/evidence" }, "Evidence files"), h("a", { class: "btn primary", href: "#/audit" }, "Audit"))),
    panel("Detector thresholds", "Override with LAPPATO_MCB__THRESHOLDS__<DOMAIN>__<NAME> or a [thresholds.<domain>] table in the TOML file.",
      table([
        { key: "name", label: "Name", render: (r) => h("span", { class: "mono" }, r.name) },
        { key: "value", label: "Value", num: true },
        { key: "default", label: "Default", num: true },
        { key: "overridden", label: "", render: (r) => (r.overridden ? h("span", { class: "badge write" }, "overridden") : "") },
        { key: "kind", label: "Source", render: (r) => (r.kind === "unsourced" ? h("span", { class: "muted" }, "no stated source") : h("span", { title: r.source || "" }, `${r.kind}: ${r.source}`)) },
      ], t.thresholds, { emptyText: "This manifest has no numeric thresholds." })));
}

// *****************************************************************************
// ** VIEW
// *****************************************************************************
export default {
  id: "manifests",
  label: "Manifests",
  title: "Domain manifests",
  subtitle: "What each domain checks, which evidence it reads and how it searches (describe_manifest, get_thresholds).",
  async render(root) {
    const manifests = await getManifests();
    const filter = h("input", { type: "search", placeholder: "Filter domains" });
    const nav = h("div", { class: "list" });
    const target = h("div", {});
    let current = prefs.get("domain", "wdbc");
    const draw = () => {
      clear(nav);
      const q = filter.value.toLowerCase();
      for (const m of manifests.filter((x) => x.domain.includes(q))) {
        nav.append(h("button", { type: "button", class: m.domain === current ? "on" : null, onClick: () => select(m.domain) },
          h("span", {}, m.domain, m.maturity === "reviewed" ? h("span", { class: "muted small", title: MATURITY.reviewed }, " ✓") : null),
          h("span", { class: "muted small" }, `${m.n_evidence_gated}+${m.n_structural}`)));
      }
    };
    const select = (domain) => {
      current = domain;
      prefs.set("domain", domain);
      draw();
      load(target, () => detail(domain), 300);
    };
    filter.addEventListener("input", draw);
    root.append(h("div", { class: "split" },
      panel(null, null, h("div", { class: "stack" }, filter, h("div", { class: "small muted" }, "evidence-gated + structural weaknesses; ✓ reviewed manifest"), nav)),
      target));
    select(manifests.some((m) => m.domain === current) ? current : manifests[0].domain);
  },
};
