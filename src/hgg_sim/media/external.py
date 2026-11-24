"""Adapter for media implemented as plain Python callables (e.g. surrogates).

Config example::

    [medium]
    type = "callable"
    function = "my_package.surrogate:predict"   # f(A, E, time) -> dpdt or (dpdt, diagnostics)
    options = { checkpoint = "model.pt" }       # forwarded as keyword arguments

The callable receives arrays of shape ``(n_points, nt)`` and must be
importable in every worker process.
"""
from __future__ import annotations

import importlib
from typing import Callable

import numpy as np

from ..registry import MEDIA
from .base import Medium, MediumResponse


def import_object(path: str):
    module, _, attr = path.partition(":")
    if not attr:
        raise ValueError(f"expected 'module:attribute', got '{path}'")
    obj = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


@MEDIA.register("callable")
class CallableMedium(Medium):
    def __init__(self, time, units, function: str | Callable, options: dict | None = None,
                 local: bool = True):
        super().__init__(time, units)
        self.function_ref = function
        self.options = dict(options or {})
        self.local = local
        self._func = import_object(function) if isinstance(function, str) else function

    def response(self, A, E):
        out = self._func(A, E, self.time, **self.options)
        if isinstance(out, tuple):
            dpdt, diag = out
        else:
            dpdt, diag = out, {}
        dpdt = np.asarray(dpdt, dtype=float)
        if dpdt.shape != A.shape:
            raise ValueError(f"medium callable returned shape {dpdt.shape}, expected {A.shape}")
        return MediumResponse(dpdt, dict(diag))

    def __getstate__(self):
        state = self.__dict__.copy()
        if isinstance(self.function_ref, str):
            state["_func"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self._func is None:
            self._func = import_object(self.function_ref)

    def describe(self):
        ref = self.function_ref if isinstance(self.function_ref, str) else repr(self.function_ref)
        return {**super().describe(), "function": ref, "options": self.options}
