# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS = {
    "FastGenModel": (".model", "FastGenModel"),
    "DMD2Model": (".distribution_matching.dmd2", "DMD2Model"),
    "DualTeacherDMD2Model": (".distribution_matching.dual_teacher_dmd2", "DualTeacherDMD2Model"),
    "TA2MVModel": (".distribution_matching.ta2mv", "TA2MVModel"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
