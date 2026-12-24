# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/foundation/test_thresholds.py
# ║ FUNCTION  Threshold tables: lookup order, run scope isolation across
# ║           successive and concurrent audits, process-wide overrides.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import threading

import pytest

from lappato_mcb import manifests
from lappato_mcb.detection import detect
from lappato_mcb.foundation.errors import ConfigurationError
from lappato_mcb.foundation.settings import load_settings
from lappato_mcb.foundation.thresholds import ThresholdTable, effective, threshold_scope
from lappato_mcb.manifests import tabular_generic

CALIBRATION = "probability_calibration"


def _settings(ece: float | None):
    base = load_settings(environ={})
    if ece is None:
        return base
    return base.with_overrides({"thresholds": {"tabular_generic": {"ece_warning": ece}}})


def _calibration_active(folder, settings) -> bool:
    manifest, _ = manifests.get("tabular_generic", settings)
    by_id = {d.weakness: d for d in detect(manifest, folder, settings)}
    return by_id[CALIBRATION].active


@pytest.fixture
def ece_folder(tmp_path):
    (tmp_path / "tabular_calibration.csv").write_text("ece\n0.08\n")
    return tmp_path


# ******************************************************************************
# ** LOOKUP ORDER
# ******************************************************************************


def test_lookup_order_scope_then_process_then_default():
    t = ThresholdTable("__test_domain__", {"a": 1.0, "b": 2.0})
    assert t["a"] == 1.0
    t.override({"a": 5.0})
    assert t["a"] == 5.0
    with threshold_scope({"__test_domain__": {"a": 9.0}}):
        assert t["a"] == 9.0 and t["b"] == 2.0
    assert t["a"] == 5.0
    t.reset()
    assert dict(t) == {"a": 1.0, "b": 2.0}


def test_scope_is_removed_when_the_block_raises():
    with pytest.raises(RuntimeError), threshold_scope({"tabular_generic": {"ece_warning": 0.3}}):
        assert tabular_generic.THRESHOLDS["ece_warning"] == 0.3
        raise RuntimeError
    assert tabular_generic.THRESHOLDS["ece_warning"] == 0.05


def test_unknown_threshold_name_is_rejected():
    with pytest.raises(ConfigurationError), threshold_scope({"tabular_generic": {"ece_warnin": 0.1}}):
        pass


def test_effective_does_not_leak():
    assert effective("tabular_generic", {"tabular_generic": {"ece_warning": 0.2}})["ece_warning"] == 0.2
    assert tabular_generic.THRESHOLDS["ece_warning"] == 0.05


# ******************************************************************************
# ** ISOLATION BETWEEN AUDITS
# ******************************************************************************


def test_successive_audits_do_not_inherit_thresholds(ece_folder):
    # ECE 0.08 with ece_warning 0.05 -> 0.10 -> 0.05: active, inactive, active.
    # Before 2.2.0 the third run stayed inactive (the 0.10 override persisted).
    assert _calibration_active(ece_folder, _settings(None)) is True
    assert _calibration_active(ece_folder, _settings(0.10)) is False
    assert _calibration_active(ece_folder, _settings(None)) is True
    assert _calibration_active(ece_folder, _settings(0.05)) is True


def test_concurrent_audits_use_their_own_thresholds(ece_folder):
    results: dict[str, list[bool]] = {"strict": [], "lenient": []}
    barrier = threading.Barrier(2)

    def run(name: str, ece: float) -> None:
        settings = _settings(ece)
        barrier.wait()
        for _ in range(20):
            results[name].append(_calibration_active(ece_folder, settings))

    threads = [threading.Thread(target=run, args=("strict", 0.05)),
               threading.Thread(target=run, args=("lenient", 0.10))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results["strict"] == [True] * 20
    assert results["lenient"] == [False] * 20


def test_process_override_is_visible_to_every_audit_until_reset(ece_folder):
    try:
        tabular_generic.override_thresholds({"ece_warning": 0.10})
        assert _calibration_active(ece_folder, _settings(None)) is False
        assert _calibration_active(ece_folder, _settings(0.05)) is True  # run scope wins
    finally:
        tabular_generic.THRESHOLDS.reset()
    assert _calibration_active(ece_folder, _settings(None)) is True


# ******************************************************************************
# ** PROVENANCE OF THE DEFAULTS AND THRESHOLDS READ BY A DETECTOR
# ******************************************************************************


def test_every_threshold_has_a_known_provenance_kind():
    from lappato_mcb.foundation.thresholds import SOURCE_KINDS, TABLES
    kinds = {}
    for domain in manifests.DOMAINS:          # other tests register tables of their own
        table = TABLES[domain]
        for name, default in table.defaults.items():
            prov = table.provenance(name)
            assert prov.kind in SOURCE_KINDS
            kinds[prov.kind] = kinds.get(prov.kind, 0) + 1
            if prov.kind == "definition":
                assert default == 0.0, (domain, name)
            if prov.kind == "convention" and "alpha = 0.05" in prov.source:
                assert default == 0.05, (domain, name)
            if prov.kind != "unsourced":
                assert prov.source, (domain, name)
    assert sum(kinds.values()) == 173
    assert kinds == {"unsourced": 138, "citation": 13, "convention": 10, "definition": 10,
                     "demo": 1, "setting": 1}


def test_provenance_for_an_unknown_threshold_is_refused():
    from lappato_mcb.foundation.thresholds import ThresholdTable
    with pytest.raises(ValueError, match="unknown threshold"):
        ThresholdTable("test_provenance_domain", {"a": 1.0}, {"b": ("citation", "x")})
    with pytest.raises(ValueError, match="unknown provenance kind"):
        ThresholdTable("test_provenance_domain", {"a": 1.0}, {"a": ("folklore", "x")})


def test_detection_reports_the_thresholds_it_read(tmp_path):
    import dataclasses

    from lappato_mcb import manifests
    from lappato_mcb.detection import detect
    from lappato_mcb.foundation.settings import get_settings
    (tmp_path / "pipeline_class_counts.csv").write_text("class,count\nA,50\nB,40\n", encoding="utf-8")
    manifest, _ = manifests.get("pipeline_health")
    s = dataclasses.replace(get_settings(), thresholds={"pipeline_health": {"min_minority_n": 30.0}})
    by_id = {d.weakness: d for d in detect(manifest, tmp_path, s)}
    t = by_id["small_minority_class"].thresholds
    assert set(t) == {"min_minority_n"}
    assert t["min_minority_n"]["value"] == 30.0 and t["min_minority_n"]["default"] == 100.0
    assert t["min_minority_n"]["overridden"] is True and t["min_minority_n"]["kind"] == "citation"
    assert "doi:10.1002/sim.6787" in t["min_minority_n"]["source"]
    assert by_id["small_minority_class"].status == "passed"
    assert by_id["train_test_overlap_detected"].thresholds == {}        # absent file: nothing read


def test_threshold_markdown_marks_unsourced_values():
    from lappato_mcb.engine.cards import threshold_markdown
    text = threshold_markdown({
        "a": {"value": 2.0, "default": 1.0, "overridden": True, "kind": "unsourced", "source": ""},
        "b": {"value": 0.05, "default": 0.05, "overridden": False, "kind": "convention", "source": "alpha"},
    })
    assert text == "`a` = 2.0 (no stated source, default 1.0); `b` = 0.05 (convention: alpha)"
