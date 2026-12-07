# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/foundation/test_errors.py
# ║ FUNCTION  Structured error hierarchy and its conversion to ErrorInfo.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json

import pytest

from lappato_mcb.foundation import errors


@pytest.mark.parametrize("cls, builtin", [
    (errors.ConfigurationError, ValueError),
    (errors.InvalidArgumentError, ValueError),
    (errors.UnknownDomainError, KeyError),
    (errors.UnknownOperationError, KeyError),
    (errors.SchemaNotFoundError, FileNotFoundError),
    (errors.PathOutsideRootError, ValueError),
    (errors.ProjectNotFoundError, FileNotFoundError),
    (errors.DependencyMissingError, ImportError),
])
def test_library_errors_keep_builtin_compatibility(cls, builtin):
    exc = cls("boom")
    assert isinstance(exc, builtin)
    assert isinstance(exc, errors.LappatoError)


def test_codes_are_unique_and_non_empty():
    classes = [c for c in vars(errors).values()
               if isinstance(c, type) and issubclass(c, errors.LappatoError)]
    codes = [c.code for c in classes]
    assert all(codes)
    assert len(codes) == len(set(codes))


def test_describe_library_error_keeps_hint_and_details():
    info = errors.describe_error(
        errors.UnknownDomainError("no such domain", hint="list them", details={"known": ["a"]})
    )
    assert info.code == errors.UnknownDomainError.code
    assert info.message == "no such domain"
    assert info.hint == "list them"
    assert info.details == {"known": ["a"]}
    json.dumps(info.to_dict())


def test_describe_foreign_error_is_internal_error():
    info = errors.describe_error(ZeroDivisionError("division by zero"))
    assert info.code == "internal_error"
    assert info.type == "ZeroDivisionError"
    assert "division by zero" in info.message
