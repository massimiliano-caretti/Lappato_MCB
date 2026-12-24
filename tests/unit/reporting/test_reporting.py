# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/reporting/test_reporting.py
# ║ FUNCTION  Report packs (parsers, summaries, figures, fallback) and the
# ║           run-analysis bundle built from the audit's own artefacts.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import pytest

from lappato_mcb import LAPPATO_MCB
from lappato_mcb.reporting import analysis, packs
from tests.support import FakeGateway, simple_manifest

SUMMARY_KEYS = ("n_experiments", "headline_metric_name", "headline_metric_mean",
                "headline_metric_sd", "headline_metric_n", "secondary_metrics")

# ******************************************************************************
# ** PACKS
# ******************************************************************************


def test_three_packs_registered():
    assert set(packs.REGISTRY) == {"wdbc", "nlp", "timeseries"}


@pytest.mark.parametrize("name", ["wdbc", "nlp", "timeseries"])
def test_pack_parsers_match_csvs_and_summary_schema(name):
    pack = packs.REGISTRY[name]
    assert set(pack.pipeline_csvs) == set(pack.parsers) and pack.pipeline_csvs
    summary = pack.summarise({k: [] for k in pack.parsers})
    assert all(k in summary for k in SUMMARY_KEYS)


@pytest.mark.parametrize("name", ["wdbc", "nlp", "timeseries"])
def test_pack_figures_have_captions(name):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    pack = packs.REGISTRY[name]
    figures = pack.build_figures({k: [] for k in pack.parsers})
    for fid, fig in figures.items():
        assert isinstance(fig, Figure) and fid in pack.captions


def test_unknown_run_tag_gets_fallback_pack():
    pack = packs.get("totally-new-domain")
    assert pack.run_tag == "totally-new-domain"
    assert pack.pipeline_csvs == {}
    assert pack.summarise({})["n_experiments"] == 0


def test_packs_import_without_matplotlib_use():
    # Importing the reporting layer must not import matplotlib (lazy proxy).
    import subprocess
    import sys

    code = "import sys, lappato_mcb.reporting; print('matplotlib' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# ******************************************************************************
# ** ANALYSIS BUNDLE
# ******************************************************************************


def test_load_all_summarises_a_real_cycle(tmp_path):
    cp = tmp_path / "checkpoints"
    cp.mkdir()
    (cp / "calibration.csv").write_text("brier\n0.2\n")
    gw = FakeGateway({("arXiv", "calibration probabilistic classifier"): [
        {"id": "p1", "title": "Calibration", "year": "2025"},
        {"id": "p2", "title": "Isotonic regression for calibration", "year": "2024"},
    ]})
    LAPPATO_MCB(tmp_path, manifest=simple_manifest(), run_tag="custom", gateway=gw).run_once()
    bundle = analysis.load_all(cp, "custom")
    assert bundle["run_tag"] == "custom"
    assert len(bundle["papers"]) == 2
    meta = analysis.summarise_meta_log(bundle["meta_log"])
    assert meta["n_cycles"] == 1 and meta["total_raw_hits"] == 2 and meta["total_kept"] == 2
    assert analysis.summarise_meta_log([])["n_cycles"] == 0
    assert len(bundle["weakness_cards"]) == 1
