"""Convergence order of the marching schemes on dE/dz = (mu + nu) E."""
import numpy as np
import pytest

from hgg_sim.propagation import (AdamsMoulton2, EulerPredictorCorrector, IntegratingFactorAM2,
                                 IntegratingFactorEuler, RHSResult)

MU, NU = -0.7 + 1.3j, -0.4 + 0.9j  # "linear" (exactly integrated) and "medium" parts


class ExpPropagator:
    def apply(self, E, h):
        return np.exp(MU * h) * E


def full_rhs(E, z):
    return RHSResult((MU + NU) * E, None)


def medium_rhs(E, z):
    return RHSResult(NU * E, None)


def integrate(kind, n, length=1.0, boot=4):
    h = length / n
    E = np.array([1.0 + 0j])
    if kind in ("euler", "if_euler"):
        st = (EulerPredictorCorrector(h) if kind == "euler" else IntegratingFactorEuler(h, ExpPropagator()))
        rhs = full_rhs if kind == "euler" else medium_rhs
        for k in range(n):
            E, _ = st.step(rhs, E, k * h)
        return E[0]
    if kind == "am2":
        st, b, rhs = AdamsMoulton2(h), EulerPredictorCorrector(h / boot), full_rhs
    else:
        st, b, rhs = (IntegratingFactorAM2(h, ExpPropagator()),
                      IntegratingFactorEuler(h / boot, ExpPropagator()), medium_rhs)
    st.set_history(rhs(E, 0.0).dEdz)
    for i in range(boot):
        E, _ = b.step(rhs, E, i * h / boot)
    for k in range(1, n):
        E, _ = st.step(rhs, E, k * h)
    return E[0]


@pytest.mark.parametrize("kind,order", [("euler", 1), ("if_euler", 1), ("am2", 2), ("if_am2", 2)])
def test_convergence_order(kind, order):
    exact = np.exp(MU + NU)
    errs = [abs(integrate(kind, n) - exact) for n in (40, 80, 160)]
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(np.abs(rates - order) < 0.25), rates


def test_integrating_factor_exact_without_medium():
    h = 0.37
    st = IntegratingFactorAM2(h, ExpPropagator())
    E = np.array([1.0 + 0j])
    zero = lambda E, z: RHSResult(np.zeros_like(E), None)
    st.set_history(np.zeros(1))
    for k in range(5):
        E, _ = st.step(zero, E, k * h)
    assert E[0] == pytest.approx(np.exp(MU * 5 * h), rel=1e-13)


def test_am2_requires_history():
    with pytest.raises(RuntimeError):
        AdamsMoulton2(0.1).step(full_rhs, np.ones(1), 0.0)


def test_am2_state_roundtrip():
    st = AdamsMoulton2(0.1)
    st.set_history(np.arange(3.0))
    st2 = AdamsMoulton2(0.1)
    st2.load_state_dict(st.state_dict())
    assert np.array_equal(st2.f_prev, np.arange(3.0))
