# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    gui/tests/test_api.py
# ║ FUNCTION  JSON API of the GUI: health, catalogue, operation calls, the
# ║           request guards, structured errors with HTTP statuses, and the
# ║           activity feed.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from lappato_mcb_gui.server import STATUS_BY_CODE

from lappato_mcb.operations import catalogue

HEADERS = {"X-Lappato-Client": "gui"}


def run(client, name: str, arguments: dict | None = None, headers: dict | None = None):
    """POST an operation call the way the front end does."""
    return client.post(f"/api/operations/{name}", json={"arguments": arguments or {}},
                       headers=HEADERS if headers is None else headers)

# ******************************************************************************
# ** READ-ONLY ENDPOINTS
# ******************************************************************************


def test_index_is_served_without_cache(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert response.headers["cache-control"] == "no-store"
    assert '<script type="module" src="/static/js/app.js">' in response.text


def test_static_assets_are_served(client):
    for path in ("/static/js/app.js", "/static/css/app.css", "/static/logo.svg", "/static/js/views/console.js"):
        assert client.get(path).status_code == 200, path


def test_health_reports_versions_and_sandbox(client, sandbox):
    body = client.get("/api/health").json()
    assert body["ok"] is True
    assert body["root"] == str(sandbox.resolve())
    assert body["default_offline"] is True
    assert body["sources"]
    assert body["library_version"] and body["gui_version"]
    assert body["home"]  # the front end shows paths under it as "~/..."


def test_operations_lists_the_whole_catalogue(client):
    body = client.get("/api/operations").json()
    assert [op["name"] for op in body["operations"]] == [op.name for op in catalogue()]
    first = body["operations"][0]
    assert {"name", "category", "input_schema", "read_only", "open_world", "examples"} <= set(first)


# ******************************************************************************
# ** OPERATION CALLS
# ******************************************************************************


def test_run_operation_returns_result_and_latency(client):
    response = run(client, "list_manifests")
    body = response.json()
    assert response.status_code == 200
    assert body["ok"] is True and body["operation"] == "list_manifests"
    assert body["duration_ms"] >= 0
    assert len(body["result"]["manifests"]) == 35


def test_run_operation_with_arguments(client):
    body = run(client, "deduplicate_titles", {"titles": ["Attention is all you need", "Attention Is All You Need."]}).json()
    assert [r["duplicate"] for r in body["result"]["results"]] == [False, True]


def test_offline_audit_dry_run_writes_nothing(client, sandbox):
    body = run(client, "run_audit", {"domain": "wdbc", "write_outputs": False}).json()
    assert body["ok"] is True
    assert body["result"]["offline"] is True
    assert set(body["result"]["active_weaknesses"]) == {"tabular_baseline_alternatives", "decision_curve_missing"}
    assert list((sandbox / "checkpoints").iterdir()) == []


# ******************************************************************************
# ** GUARDS AND STRUCTURED ERRORS
# ******************************************************************************


def test_missing_client_header_is_forbidden(client):
    response = run(client, "list_manifests", headers={})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden"


def test_body_size_limit(client, gui_settings):
    big = {"titles": ["x" * 1000] * (gui_settings.max_body_bytes // 1000 + 10)}
    response = run(client, "deduplicate_titles", big)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_body_that_is_not_json(client):
    response = client.post("/api/operations/list_manifests", content=b"{nope", headers={"X-Lappato-Client": "gui"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_argument"


def test_body_with_wrong_shape(client):
    response = client.post("/api/operations/list_manifests", json={"arguments": [1, 2]}, headers={"X-Lappato-Client": "gui"})
    assert response.status_code == 400


def test_unknown_operation(client):
    response = run(client, "no_such_operation")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "unknown_operation"


def test_invalid_argument_carries_details(client):
    error = run(client, "describe_manifest", {"domain": "nope"}).json()["error"]
    assert error["code"] == "invalid_argument"
    assert "wdbc" in error["details"]["accepted"]


def test_path_outside_the_sandbox_is_refused(client):
    response = run(client, "validate_evidence", {"domain": "wdbc", "project_root": "../.."})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "path_outside_root"


def test_every_error_code_has_a_status():
    assert all(400 <= status < 600 for status in STATUS_BY_CODE.values())


def test_untrusted_host_is_rejected(client):
    assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 400


# ******************************************************************************
# ** ACTIVITY FEED
# ******************************************************************************


def test_activity_records_operation_spans(client):
    run(client, "list_sources")
    records = client.get("/api/activity?after=0&limit=1000").json()["records"]
    spans = [r for r in records if r.get("span") == "operation.list_sources"]
    assert spans and spans[-1]["status"] == "ok" and spans[-1]["duration_ms"] >= 0
    last = records[-1]["seq"]
    assert client.get(f"/api/activity?after={last}").json()["records"] == []


def test_activity_rejects_bad_parameters(client):
    response = client.get("/api/activity?after=x")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_argument"
