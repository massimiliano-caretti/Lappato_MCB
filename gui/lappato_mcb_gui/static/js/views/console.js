// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/views/console.js
// ║ FUNCTION  Generic console over the whole operation catalogue: a form built
// ║           from each operation's schema, the raw JSON result, and the same
// ║           call written for Python, the command line and MCP.
// ╚═════════════════════════════════════════════════════════════════════════════
import { h, icon, fmt, clear } from "../dom.js";
import { panel, jsonTree, code, tabs, empty } from "../components.js";
import { getCatalogue } from "../store.js";
import { schemaForm, equivalentCalls } from "../forms.js";
import { runner } from "./common.js";

// *****************************************************************************
// ** OPERATION PANEL
// *****************************************************************************
function badges(op) {
  return h("div", { class: "row" },
    h("span", { class: "badge" }, op.category),
    op.read_only ? h("span", { class: "badge ro" }, "read-only") : h("span", { class: "badge write" }, "writes files"),
    op.open_world ? h("span", { class: "badge net" }, "may use the network") : h("span", { class: "badge" }, "local"),
    op.idempotent ? h("span", { class: "badge" }, "idempotent") : null);
}

function operationPanel(op) {
  const formHost = h("div", {});
  const callsHost = h("div", {});
  const result = h("div", {}, empty("No result yet", "Fill the form and press Run.", "console"));
  let form;
  const drawForm = (initial) => {
    form = schemaForm(op.input_schema, initial);
    clear(formHost).append(form.node);
  };
  const drawCalls = () => {
    let args;
    try {
      args = form.read();
    } catch {
      return;
    }
    const calls = equivalentCalls(op.name, args);
    clear(callsHost).append(tabs([
      { label: "Python", render: () => code(calls.python) },
      { label: "CLI", render: () => code(calls.cli) },
      { label: "MCP", render: () => code(calls.mcp) },
    ]));
  };
  drawForm(op.examples?.[0] || {});
  drawCalls();
  formHost.addEventListener("change", drawCalls);
  formHost.addEventListener("input", drawCalls);
  const button = h("button", { class: "btn primary", type: "button" }, icon("play"), "Run");
  runner(button, result, op.name, () => form.read(), (r, out) =>
    h("div", { class: "stack" }, h("div", { class: "muted small" }, `${op.name} · ${fmt.ms(out.duration_ms)}`), jsonTree(r)));
  const details = op.description.replace(/``/g, "").replace(op.summary.replace(/``/g, ""), "").trim();
  const examples = (op.examples || []).map((ex, i) => h("button", { type: "button", class: "chip", onClick: () => { drawForm(ex); drawCalls(); } }, `example ${i + 1}`));
  return h("div", { class: "stack" },
    panel(op.title, op.summary, h("div", { class: "stack" },
      badges(op),
      details ? h("p", { class: "small", style: { whiteSpace: "pre-wrap", margin: 0 } }, details) : null,
      op.returns ? h("p", { class: "small muted", style: { margin: 0 } }, h("b", {}, "Returns: "), op.returns.replace(/``/g, "")) : null,
      examples.length ? h("div", { class: "chips" }, examples) : null,
      formHost,
      h("div", { class: "row" }, button)), h("span", { class: "mono small muted" }, op.name)),
    h("div", { class: "grid grid-2" }, panel("Result", "", result), panel("Same call elsewhere", "Python library, command line, MCP tools/call.", callsHost)));
}

// *****************************************************************************
// ** VIEW
// *****************************************************************************
export default {
  id: "console",
  label: "Operation console",
  title: "Operation console",
  subtitle: "Every operation of the catalogue, with forms generated from its schema.",
  async render(root, param) {
    const ops = await getCatalogue();
    const nav = h("div", { class: "list" });
    const target = h("div", {});
    const select = (name) => {
      const op = ops.find((o) => o.name === name) || ops[0];
      [...nav.children].forEach((b) => b.classList.toggle("on", b.dataset.name === op.name));
      clear(target).append(operationPanel(op));
      history.replaceState(null, "", `#/console/${op.name}`);
    };
    let category = null;
    for (const op of ops) {
      if (op.category !== category) {
        category = op.category;
        nav.append(h("div", { class: "nav-group", style: { margin: "10px 10px 2px" } }, category));
      }
      nav.append(h("button", { type: "button", dataset: { name: op.name }, onClick: () => select(op.name) },
        h("span", { class: "mono small" }, op.name), op.read_only ? null : h("span", { class: "badge write" }, "w")));
    }
    root.append(h("div", { class: "split" }, panel(null, null, nav), target));
    select(param || ops[0].name);
  },
};
