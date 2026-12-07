// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/api.js
// ║ FUNCTION  Client of the GUI's JSON API: run an operation, read the
// ║           catalogue, health and activity; failures become ApiError with
// ║           the library's structured error (code, message, hint, details).
// ╚═════════════════════════════════════════════════════════════════════════════

const HEADERS = { "Content-Type": "application/json", "X-Lappato-Client": "gui" };

export class ApiError extends Error {
  constructor(info) {
    super(info?.message || "request failed");
    this.info = { code: "network_error", message: this.message, hint: "", details: {}, ...info };
  }
}

async function request(url, options = {}) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (exc) {
    throw new ApiError({ code: "network_error", message: String(exc), hint: "Is the GUI server still running?" });
  }
  let data;
  try {
    data = await response.json();
  } catch {
    throw new ApiError({ code: "bad_response", message: `HTTP ${response.status} without JSON body` });
  }
  if (!data.ok) throw new ApiError(data.error);
  return data;
}

// *****************************************************************************
// ** ENDPOINTS
// *****************************************************************************

/** Run a library operation; resolves to {result, duration_ms}. */
export async function call(name, args = {}) {
  return request(`/api/operations/${encodeURIComponent(name)}`, {
    method: "POST",
    headers: HEADERS,
    body: JSON.stringify({ arguments: args }),
  });
}

/** Shortcut returning only the result object. */
export async function run(name, args = {}) {
  return (await call(name, args)).result;
}

export const health = () => request("/api/health");
export const catalogue = async () => (await request("/api/operations")).operations;
export const activity = async (after = 0, limit = 300) =>
  (await request(`/api/activity?after=${after}&limit=${limit}`)).records;
