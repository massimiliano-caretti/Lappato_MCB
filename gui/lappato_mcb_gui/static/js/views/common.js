// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/views/common.js
// ║ FUNCTION  Controls shared by several views: the domain / project-folder
// ║           picker (remembered across views) and an operation runner that
// ║           renders the result or the structured error into a target.
// ╚═════════════════════════════════════════════════════════════════════════════
import { h, clear, fmt } from "../dom.js";
import { call } from "../api.js";
import { busy, errorBox, toast } from "../components.js";
import { getManifests, prefs } from "../store.js";

// *****************************************************************************
// ** DOMAIN AND PROJECT PICKER
// *****************************************************************************

/**
 * @param {{project?: boolean, onChange?: Function}} options
 * @returns {Promise<{node, value: () => {domain, project_root}, select}>}
 */
export async function domainPicker({ project = true, onChange = null } = {}) {
  const manifests = await getManifests();
  const domain = h("select", { "aria-label": "Domain" },
    manifests.map((m) => h("option", { value: m.domain }, `${m.domain}  (${m.n_weaknesses} weaknesses)`)));
  domain.value = prefs.get("domain", "wdbc");
  if (!domain.value) domain.value = manifests[0]?.domain || "";
  const root = h("input", { type: "text", value: prefs.get("project_root", "."), "aria-label": "Project folder" });
  const value = () => ({ domain: domain.value, ...(project ? { project_root: root.value || "." } : {}) });
  const changed = () => {
    prefs.set("domain", domain.value);
    prefs.set("project_root", root.value || ".");
    onChange?.(value());
  };
  domain.addEventListener("change", changed);
  root.addEventListener("change", changed);
  const node = h("div", { class: "form-grid" },
    h("label", { class: "field" }, h("span", {}, "Domain manifest"), domain),
    project ? h("label", { class: "field" }, h("span", {}, "Project folder"), root,
      h("small", {}, "Relative to the sandbox root; audits read and write its checkpoints/ folder.")) : null);
  return { node, value, select: (d) => { domain.value = d; changed(); } };
}

// *****************************************************************************
// ** OPERATION RUNNER
// *****************************************************************************

/**
 * Run `name` with `args()` when `button` is clicked and render into `target`.
 * @returns {Function} trigger (also usable without a click)
 */
export function runner(button, target, name, args, render) {
  const trigger = async () => {
    let parameters;
    try {
      parameters = args();
    } catch (exc) {
      clear(target).append(errorBox(exc));
      return;
    }
    try {
      const out = await busy(button, () => call(name, parameters));
      clear(target).append(render(out.result, out));
      toast(`${name} finished in ${fmt.ms(out.duration_ms)}`, true);
    } catch (exc) {
      clear(target).append(errorBox(exc));
      toast(`${name} failed: ${exc.info?.code || "error"}`, false);
    }
  };
  button.addEventListener("click", trigger);
  return trigger;
}

