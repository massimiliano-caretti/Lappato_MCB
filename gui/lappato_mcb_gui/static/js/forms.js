// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/forms.js
// ║ FUNCTION  Build an input form from an operation's JSON schema and read it
// ║           back into an arguments object; also renders the equivalent
// ║           Python, CLI and MCP calls for the same arguments.
// ╚═════════════════════════════════════════════════════════════════════════════
import { h } from "./dom.js";

// *****************************************************************************
// ** FIELD WIDGETS
// ** Each widget returns {node, read()}; read() yields undefined to omit the
// ** argument (so the operation applies its own default).
// *****************************************************************************
function selectWidget(options, current, allowUnset) {
  const select = h("select", {},
    allowUnset ? h("option", { value: "" }, "(default)") : null,
    options.map((o) => h("option", { value: o, selected: o === current || null }, o)));
  return { node: select, read: () => (select.value === "" ? undefined : select.value) };
}

function booleanWidget(name, spec, current) {
  if (spec.nullable) {
    const value = current === true ? "true" : current === false ? "false" : "";
    const select = h("select", {},
      h("option", { value: "" }, "(default)"), h("option", { value: "true" }, "true"), h("option", { value: "false" }, "false"));
    select.value = value;
    return { node: select, read: () => (select.value === "" ? undefined : select.value === "true") };
  }
  const input = h("input", { type: "checkbox", checked: current ?? spec.default ?? false });
  return {
    node: h("label", { class: "switch" }, input, h("span", { class: "label" }, h("b", {}, input.checked ? "on" : "off"))),
    read: () => input.checked,
    input,
  };
}

function textArrayWidget(current) {
  const area = h("textarea", { placeholder: "one value per line", rows: 4 }, (current || []).join("\n"));
  return {
    node: area,
    read: () => {
      const lines = area.value.split("\n").map((s) => s.trim()).filter(Boolean);
      return lines.length ? lines : undefined;
    },
  };
}

function jsonWidget(current, placeholder) {
  const area = h("textarea", { placeholder, rows: 6 }, current === undefined ? "" : JSON.stringify(current, null, 2));
  return {
    node: area,
    read: () => {
      const text = area.value.trim();
      if (!text) return undefined;
      try {
        return JSON.parse(text);
      } catch (exc) {
        throw new Error(`invalid JSON: ${exc.message}`);
      }
    },
  };
}

function widgetFor(name, spec, current) {
  if (spec.enum) return selectWidget(spec.enum, current ?? spec.default, Boolean(spec.nullable));
  if (spec.type === "boolean") return booleanWidget(name, spec, current);
  if (spec.type === "integer" || spec.type === "number") {
    const input = h("input", { type: "number", step: spec.type === "integer" ? "1" : "any", value: current ?? spec.default ?? "", placeholder: spec.nullable ? "(default)" : "" });
    return { node: input, read: () => (input.value === "" ? undefined : Number(input.value)) };
  }
  if (spec.type === "array" && spec.items?.type === "string") return textArrayWidget(current);
  if (spec.type === "array" || spec.type === "object") return jsonWidget(current, spec.type === "array" ? "[ … ]" : "{ … }");
  const input = h("input", { type: "text", value: current ?? spec.default ?? "" });
  return { node: input, read: () => (input.value === "" && spec.default === undefined ? undefined : input.value) };
}

// *****************************************************************************
// ** FORM
// *****************************************************************************

/**
 * @param {object} schema   the operation's input_schema
 * @param {object} initial  starting values (e.g. an example)
 * @returns {{node: HTMLElement, read: () => object}}
 */
export function schemaForm(schema, initial = {}) {
  const props = schema.properties || {};
  const required = new Set(schema.required || []);
  const widgets = {};
  const fields = Object.entries(props).map(([name, spec]) => {
    const widget = widgetFor(name, spec, initial[name]);
    widgets[name] = widget;
    const wide = spec.type === "array" || spec.type === "object" || name === "query";
    return h("label", { class: "field", style: wide ? { gridColumn: "1 / -1" } : null },
      h("span", {}, name, required.has(name) ? " *" : "", h("span", { class: "muted" }, `  ${spec.type}${spec.nullable ? " | null" : ""}`)),
      widget.node,
      spec.description ? h("small", {}, spec.description.replace(/``/g, "")) : null);
  });
  const node = fields.length ? h("div", { class: "form-grid" }, fields) : h("p", { class: "muted small" }, "This operation takes no arguments.");
  const read = () => {
    const args = {};
    for (const [name, widget] of Object.entries(widgets)) {
      const value = widget.read();
      if (value !== undefined) args[name] = value;
    }
    for (const name of required) {
      if (args[name] === undefined) throw new Error(`argument '${name}' is required`);
    }
    return args;
  };
  return { node, read };
}

// *****************************************************************************
// ** EQUIVALENT CALLS
// ** The same operation from Python, the CLI and an MCP client.
// *****************************************************************************
function pyLiteral(value) {
  if (value === null) return "None";
  if (value === true) return "True";
  if (value === false) return "False";
  if (Array.isArray(value)) return `[${value.map(pyLiteral).join(", ")}]`;
  if (typeof value === "object") return `{${Object.entries(value).map(([k, v]) => `${JSON.stringify(k)}: ${pyLiteral(v)}`).join(", ")}}`;
  return JSON.stringify(value);
}

function shellQuote(text) {
  return /^[A-Za-z0-9_./:=-]+$/.test(text) ? text : `'${text.replace(/'/g, "'\\''")}'`;
}

function cliArgs(args) {
  const parts = [];
  for (const [key, value] of Object.entries(args)) {
    const flag = `--${key.replace(/_/g, "-")}`;
    if (value === true) parts.push(flag);
    else if (value === false) parts.push(`--no-${key.replace(/_/g, "-")}`);
    else if (Array.isArray(value)) parts.push(flag, ...value.map((v) => shellQuote(typeof v === "string" ? v : JSON.stringify(v))));
    else parts.push(flag, shellQuote(typeof value === "string" ? value : JSON.stringify(value)));
  }
  return parts.join(" ");
}

/** Python (library), CLI and MCP forms of one call; the MCP tool name equals the operation name. */
export function equivalentCalls(name, args) {
  const python = [
    "import asyncio",
    "from lappato_mcb.operations import OperationContext, invoke",
    "",
    "ctx = OperationContext.local()  # online by default; the GUI uses a sandboxed context",
    `result = asyncio.run(invoke(${JSON.stringify(name)}, ctx, ${pyLiteral(args)}))`,
  ].join("\n");
  const cli = `lappato-mcb ${name.replace(/_/g, "-")} ${cliArgs(args)}`.trim();
  const mcp = JSON.stringify({ method: "tools/call", params: { name, arguments: args } }, null, 2);
  return { python, cli, mcp };
}
