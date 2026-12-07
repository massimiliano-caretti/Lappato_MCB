# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/reporting/__init__.py
# ║ FUNCTION  Reporting layer: parse a run's outputs (analysis, no extra
# ║           dependency), draw figures (plots) and assemble the PDF report
# ║           (pdf); figures and PDF need the [reports] extra (matplotlib).
# ╚═════════════════════════════════════════════════════════════════════════════
"""Turn a run's files into summaries, figures and a PDF report.

``analysis`` is importable without matplotlib. Import ``plots`` or ``pdf``
explicitly when the ``[reports]`` extra is installed.
"""
from __future__ import annotations

from . import analysis, packs

__all__ = ["analysis", "packs"]
