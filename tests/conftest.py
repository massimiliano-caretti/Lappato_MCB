# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/conftest.py
# ║ FUNCTION  Test-session isolation: embedding models installed on the
# ║           machine are never seen (a model would switch the relevance gate
# ║           to semantic); tests that need one install a tiny synthetic model.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import os
import tempfile


def pytest_configure(config):
    """Point ``[semantic] models_dir`` at an empty folder before any settings load."""
    folder = tempfile.mkdtemp(prefix="lappato_mcb_test_models_")
    os.environ["LAPPATO_MCB__SEMANTIC__MODELS_DIR"] = f'"{folder}"'
    from lappato_mcb.foundation.settings import set_settings

    set_settings(None)
