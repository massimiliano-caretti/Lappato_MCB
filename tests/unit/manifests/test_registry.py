# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/manifests/test_registry.py
# ║ FUNCTION  Domain registry, manifest entry shape, detectors of the three
# ║           demo domains, and threshold overrides (in code and from config).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import pytest

from lappato_mcb import manifests
from lappato_mcb.foundation.errors import ConfigurationError, UnknownDomainError
from lappato_mcb.foundation.settings import load_settings
from lappato_mcb.manifests import nlp, timeseries, wdbc

EXPECTED_DOMAINS = {
    "anomaly_detection", "astronomy", "biochemistry", "biology", "causal_ml", "chemistry",
    "clustering", "cybersecurity", "earth_climate", "econometrics", "epidemiology",
    "fairness", "geospatial", "graph_ml", "llm_eval", "materials_science", "mathematics",
    "medical_imaging", "neuroscience", "nlp", "pharmacology", "physics", "pipeline_health",
    "quantum_computing", "rag_eval", "recommender", "rl_eval", "robotics", "social_science",
    "speech_audio", "survival", "tabular_generic", "timeseries", "vision", "wdbc",
}

# ******************************************************************************
# ** REGISTRY
# ******************************************************************************


def test_registered_domains():
    assert set(manifests.REGISTRY) == EXPECTED_DOMAINS
    assert set(manifests.DOMAINS) == EXPECTED_DOMAINS


def test_every_manifest_has_five_entries_with_required_keys():
    for name, (entries, _) in manifests.REGISTRY.items():
        assert len(entries) >= 5, name
        for entry in entries:
            assert {"id", "title", "queries", "transplant"} <= set(entry), (name, entry.get("id"))
            assert entry["queries"], (name, entry["id"])


def test_unknown_domain_raises_structured_key_error():
    with pytest.raises(UnknownDomainError) as info:
        manifests.get("does-not-exist")
    assert isinstance(info.value, KeyError)
    assert "wdbc" in info.value.details["known"]


def test_naive_baseline_has_one_entry():
    (entry,) = manifests.naive_baseline_manifest("wdbc")
    assert entry["id"] == "naive_baseline"


# ******************************************************************************
# ** DEMO-DOMAIN DETECTORS
# ******************************************************************************


def test_wdbc_detectors(tmp_path):
    p = tmp_path / "wdbc_per_fold.csv"
    p.write_text("precision_M,recall_M,precision_B,recall_B\n0.70,0.70,0.95,0.95\n")
    assert wdbc._class_imbalance_present(p) is True
    c = tmp_path / "wdbc_calibration.csv"
    c.write_text("brier\n0.18\n")
    assert wdbc._calibration_poor(c) is True
    f = tmp_path / "wdbc_feature_importance.csv"
    f.write_text("feature,gain\nradius_worst,10\narea_worst,8\nperimeter_worst,7\n")
    assert wdbc._features_redundant(f) is True


def test_nlp_detectors(tmp_path):
    p = tmp_path / "nlp_per_class.csv"
    p.write_text("class,f1\na,0.95\nb,0.70\n")
    assert nlp._per_class_f1_spread_high(p) is True
    c = tmp_path / "nlp_confusion_top.csv"
    c.write_text("true,predicted,count,share\na,b,12,0.12\n")
    assert nlp._confusion_top_high(c) is True
    t = tmp_path / "nlp_token_importance.csv"
    t.write_text("token,weight\na,1\nhe,1\nof,1\n")
    assert nlp._stopword_dominance(t) is True


def test_timeseries_detectors(tmp_path):
    a = tmp_path / "acf.csv"
    a.write_text("lag,acf\n1,0.31\n")
    assert timeseries._residual_acf_significant(a) is True
    v = tmp_path / "var.csv"
    v.write_text("fold,variance\n0,1.0\n1,2.0\n")
    assert timeseries._heteroscedastic_residuals(v) is True
    h = tmp_path / "horizon.csv"
    h.write_text("horizon,mape\n1,1.0\n2,2.0\n")
    assert timeseries._horizon_degradation(h) is True


# ******************************************************************************
# ** THRESHOLD OVERRIDES
# ******************************************************************************


@pytest.fixture
def restore_wdbc():
    yield
    wdbc.THRESHOLDS.reset()


def test_override_in_code_changes_detector(tmp_path, restore_wdbc):
    p = tmp_path / "wdbc_calibration.csv"
    p.write_text("brier\n0.18\n")
    wdbc.override_thresholds({"brier_warning": 0.50})
    assert wdbc._calibration_poor(p) is False


def test_override_from_configuration_is_scoped_to_its_run(restore_wdbc):
    s = load_settings(environ={}).with_overrides({"thresholds": {"wdbc": {"brier_warning": 0.42}}})
    manifests.get("wdbc", s)
    assert wdbc.THRESHOLDS["brier_warning"] == wdbc.DEFAULT_THRESHOLDS["brier_warning"]
    assert manifests.thresholds("wdbc", s)["brier_warning"] == 0.42
    assert manifests.thresholds("wdbc", load_settings(environ={}))["brier_warning"] == 0.10


def test_unknown_configured_threshold_is_rejected(restore_wdbc):
    s = load_settings(environ={}).with_overrides({"thresholds": {"wdbc": {"brier_warnin": 0.42}}})
    with pytest.raises(ConfigurationError):
        manifests.get("wdbc", s)


def test_documented_timeseries_thresholds_exist():
    for key in ("acf_warning", "acf_high", "var_ratio_warning", "var_ratio_high",
                "horizon_mape_ratio_warning", "horizon_mape_ratio_high"):
        assert key in timeseries.DEFAULT_THRESHOLDS
