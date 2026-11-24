"""Marching schemes along the propagation axis.

Both schemes of the C++ code are predictor-corrector methods; the "implicit"
equations are not solved but iterated a fixed number of times, which is what
proved stable in the work notes (``impEuler`` / ``AdamsMulton``).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np

from .linear import LinearPropagator
from .rhs import RHSResult

RHS = Callable[[np.ndarray, float], RHSResult]


class Stepper(ABC):
    def __init__(self, h: float):
        self.h = float(h)

    @abstractmethod
    def step(self, rhs: RHS, E: np.ndarray, z: float) -> tuple[np.ndarray, RHSResult]:
        """Advance from z to z + h; also return the last right-hand-side evaluation."""

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass


class EulerPredictorCorrector(Stepper):
    """Implicit Euler by fixed-point iteration (``impEuler``).

    k = f(E);  repeat ``iterations`` times: k = f(E + h k);  E <- E + h k.
    First order; costs 1 + iterations RHS evaluations per step.
    """

    def __init__(self, h: float, iterations: int = 1):
        super().__init__(h)
        self.iterations = int(iterations)

    def step(self, rhs, E, z):
        r = rhs(E, z)
        for _ in range(self.iterations):
            r = rhs(E + self.h * r.dEdz, z + self.h)
        return E + self.h * r.dEdz, r


class AdamsMoulton2(Stepper):
    """Second-order Adams-Bashforth predictor + trapezoidal (Adams-Moulton) corrector.

    E* = E + h/2 (3 f(E_n) - f(E_{n-1}));  E_{n+1} = E + h/2 (f(E_n) + f(E*)).
    Needs f at the previous step: call ``set_history`` before the first step.
    """

    def __init__(self, h: float):
        super().__init__(h)
        self.f_prev: np.ndarray | None = None

    def set_history(self, f_prev: np.ndarray) -> None:
        self.f_prev = f_prev

    def step(self, rhs, E, z):
        if self.f_prev is None:
            raise RuntimeError("AdamsMoulton2 needs the RHS at the previous step (set_history)")
        f1 = rhs(E, z).dEdz
        predicted = E + 0.5 * self.h * (3.0 * f1 - self.f_prev)
        r = rhs(predicted, z + self.h)
        E_new = E + 0.5 * self.h * (f1 + r.dEdz)
        self.f_prev = f1
        return E_new, r

    def state_dict(self):
        return {} if self.f_prev is None else {"f_prev": self.f_prev}

    def load_state_dict(self, state):
        self.f_prev = state.get("f_prev")


class IntegratingFactorEuler(Stepper):
    """``EulerPredictorCorrector`` with the diffraction integrated exactly (Lawson form).

    ``rhs`` must return only the medium term N(E).
    E* = P_h (E + h N(E));  repeat ``iterations`` times: E* = P_h E + h N(E*).
    """

    def __init__(self, h: float, propagator: LinearPropagator, iterations: int = 1):
        super().__init__(h)
        self.propagator = propagator
        self.iterations = int(iterations)

    def step(self, rhs, E, z):
        P = self.propagator.apply
        r = rhs(E, z)
        PE = P(E, self.h)
        E_new = PE + self.h * P(r.dEdz, self.h)
        for _ in range(self.iterations):
            r = rhs(E_new, z + self.h)
            E_new = PE + self.h * r.dEdz
        return E_new, r


class IntegratingFactorAM2(Stepper):
    """``AdamsMoulton2`` in the interaction picture of the diffraction operator.

    E* = P_h E + h/2 (3 P_h N_n - P_2h N_{n-1});  E_{n+1} = P_h E + h/2 (P_h N_n + N(E*)).
    Exact in vacuum for any step; ``rhs`` must return only the medium term.
    """

    def __init__(self, h: float, propagator: LinearPropagator):
        super().__init__(h)
        self.propagator = propagator
        self.f_prev: np.ndarray | None = None

    def set_history(self, f_prev: np.ndarray) -> None:
        self.f_prev = f_prev

    def step(self, rhs, E, z):
        if self.f_prev is None:
            raise RuntimeError("IntegratingFactorAM2 needs the RHS at the previous step (set_history)")
        P, h = self.propagator.apply, self.h
        n1 = rhs(E, z).dEdz
        PE, Pn1 = P(E, h), P(n1, h)
        predicted = PE + 0.5 * h * (3.0 * Pn1 - P(self.f_prev, 2.0 * h))
        r = rhs(predicted, z + h)
        E_new = PE + 0.5 * h * (Pn1 + r.dEdz)
        self.f_prev = n1
        return E_new, r

    def state_dict(self):
        return {} if self.f_prev is None else {"f_prev": self.f_prev}

    def load_state_dict(self, state):
        self.f_prev = state.get("f_prev")
