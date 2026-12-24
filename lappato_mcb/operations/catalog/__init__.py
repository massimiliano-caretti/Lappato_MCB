# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/operations/catalog/__init__.py
# ║ FUNCTION  Import every operation module so that each registers itself.
# ║           One module per functional area; add a module here to extend.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

from . import audit, detection, evidence, literature, manifests, models, ranking, reports, system

AREAS = (manifests, detection, evidence, audit, literature, ranking, models, reports, system)

__all__ = ["AREAS"]
