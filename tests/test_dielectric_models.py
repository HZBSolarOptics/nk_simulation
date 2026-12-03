import numpy as np
import pytest

from dielectric_models import TL_multi, cauchy, sellmeier


def test_sellmeier_single_term_matches_formula():
    params = np.array([1, 1.5, 1.04, 0.006])
    lam = 500.0

    eps_1, eps_2, n, k = sellmeier(lam, params)

    expected = 1.5 + 1.04 * lam**2 / (lam**2 - 0.006**2)
    assert eps_1 == pytest.approx(expected)
    assert eps_2 == 0
    assert n == pytest.approx(np.sqrt(expected))
    assert k == 0


def test_sellmeier_multiple_terms_matches_formula():
    params = np.array([2, 1.5, 1.04, 0.006, 0.5, 0.02])
    lam = 600.0

    eps_1, _, n, _ = sellmeier(lam, params)

    expected = (
        1.5
        + 1.04 * lam**2 / (lam**2 - 0.006**2)
        + 0.5 * lam**2 / (lam**2 - 0.02**2)
    )
    assert eps_1 == pytest.approx(expected)
    assert n == pytest.approx(np.sqrt(expected))


def test_sellmeier_accepts_wavelength_array():
    params = np.array([1, 1.5, 1.04, 0.006])
    lam = np.array([400.0, 500.0, 600.0])

    eps_1, eps_2, n, k = sellmeier(lam, params)

    assert eps_1.shape == lam.shape
    assert np.allclose(n, np.sqrt(eps_1))
    assert np.all(eps_2 == 0)
    assert np.all(k == 0)


def test_sellmeier_negative_parameter_keeps_sentinel():
    eps_1, eps_2, n, k = sellmeier(500.0, np.array([1, 1.5, -1.0, 0.006]))

    assert eps_1 == 1e11
    assert eps_2 == 1e11
    assert n == 1e11
    assert k == 0


def test_tauc_lorentz_returns_finite_values():
    params = np.array([1, 1.5, 1.2, 0.1, 2.0, 2.0])
    lam = np.array([400.0, 500.0, 600.0])

    eps_1, eps_2, n, k = TL_multi(lam, params)

    assert np.all(np.isfinite(eps_1))
    assert np.all(np.isfinite(eps_2))
    assert np.all(np.isfinite(n))
    assert np.all(np.isfinite(k))
    assert np.all(n > 0)


def test_cauchy_term_one_matches_formula():
    params = np.array([1, 0.0, 1.5, 0.01])
    lam = 500.0

    eps_1, eps_2, n, k = cauchy(lam, params)

    expected_n = 1.5 + 0.01 / lam**2
    assert n == pytest.approx(expected_n)
    assert eps_1 == pytest.approx(expected_n**2)
    assert eps_2 == 0
    assert k == 0
