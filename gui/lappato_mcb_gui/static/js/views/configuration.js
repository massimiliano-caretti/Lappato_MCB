// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/views/configuration.js
// ║ FUNCTION  Effective library configuration, section by section, with the
// ║           files it came from and how to override each key.
// ╚═════════════════════════════════════════════════════════════════════════════
import { h, fmt } from "../dom.js";
import { run } from "../api.js";
import { panel, kv, jsonTree, code } from "../components.js";

// *****************************************************************************
// ** RENDERING
// *****************************************************************************
function scalar(value) {
  return typeof value === "object" && value !== null ? JSON.stringify(value) : String(value);
}

function section(name, values) {
  const flat = Object.entries(values).filter(([, v]) => v === null || typeof v !== "object" || Array.isArray(v));
  const nested = Object.entries(values).filter(([, v]) => v !== null && typeof v === "object" && !Array.isArray(v));
  return h("details", { class: "acc" },
    h("summary", {}, h("b", { class: "mono" }, `[${name}]`), h("span", { class: "spacer" }), h("span", { class: "muted small" }, `${Object.keys(values).length} keys`)),
    h("div", { class: "body" },
      flat.length ? kv(flat.map(([k, v]) => [k, scalar(v)])) : null,
      nested.map(([k, v]) => h("div", {}, h("div", { class: "small mono muted" }, `[${name}.${k}]`), jsonTree(v)))));
}

// *****************************************************************************
// ** VIEW
// *****************************************************************************
export default {
  id: "configuration",
  label: "Configuration",
  title: "Configuration",
  subtitle: "Effective settings of the library (get_configuration); API keys are masked.",
  async render(root) {
    const c = await run("get_configuration");
    root.append(h("div", { class: "stack" },
      h("div", { class: "grid grid-2" },
        panel("Origin", "Later sources override earlier ones.", kv([
          ["library", c.version],
          ["files", (c.origin || []).map(fmt.path).join("\n")],
          ["sandbox root", fmt.path(c.sandbox_root)],
          ["default offline", String(c.default_offline)],
        ])),
        panel("Overriding a value", "Precedence: environment > user TOML > defaults.toml.", code([
          "# environment variable: LAPPATO_MCB__<SECTION>__<KEY>",
          "export LAPPATO_MCB__HTTP__TIMEOUT_S=30",
          "",
          "# or a TOML file: $LAPPATO_MCB_CONFIG or ./lappato_mcb.toml",
          "[http]",
          "timeout_s = 30",
        ].join("\n")))),
      panel("Sections", "Values in effect for this server process.", h("div", { class: "stack" },
        Object.entries(c.settings).map(([name, values]) => section(name, values))))));
  },
};
