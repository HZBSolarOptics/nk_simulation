import numpy as np
import pytest

import load_data
from fit_cauchy import SE_C
from fit_sellmeier import RT_SM, SE_SM
from fit_TL import SE_TL
from fit_TLD import SE as SE_TLD


def _substrate(name='Corning Glass'):
    lam, m_real, m_imag = load_data.load_subs(name)
    return [lam, m_real[:, 1] + 1j * m_imag[:, 1]]


def _evaluate(model, lam, *args):
    """The fit models are scalar in wavelength, like in the GUI."""
    return np.array([model(float(lam_vac), *args) for lam_vac in lam]).T


def _assert_ellipsometry_result(psi, delta, lam):
    assert psi.shape == lam.shape
    assert delta.shape == lam.shape
    assert np.all(np.isfinite(psi))
    assert np.all(np.isfinite(delta))
    assert np.all((psi >= 0) & (psi <= np.pi / 2))


def test_sellmeier_se_model_runs():
    lam = np.linspace(500.0, 800.0, 25)
    subs = _substrate()
    params = np.array([1.0, 1.0, 0.1, 200.0])

    psi, delta = _evaluate(SE_SM, lam, 60.0, params, (1, subs))

    _assert_ellipsometry_result(psi, delta, lam)


def test_sellmeier_rt_model_is_physical():
    lam = np.linspace(500.0, 800.0, 25)
    subs = _substrate()
    params = np.array([1.0, 1.0, 0.1, 200.0])
    args = (1, 1e6, 0.0, 0.0, ['i', 'c', 'i', 'i'], subs)

    R, T = _evaluate(RT_SM, lam, params, args)

    assert R.shape == lam.shape
    assert T.shape == lam.shape
    assert np.all(np.isfinite(R))
    assert np.all(np.isfinite(T))
    assert np.all((R >= 0) & (R <= 1))
    assert np.all((T >= 0) & (T <= 1))


@pytest.mark.parametrize(
    'model, params, n_osz',
    [
        (SE_TL, [1.5, 1.2, 0.1, 2.0, 2.0, 200.0], 1),
        (SE_TLD, [1.5, 0.0, 0.0, 1.2, 0.1, 2.0, 2.0, 200.0], 1),
        (SE_C, [0.0, 1.5, 0.01, 200.0], 1),
    ],
)
def test_other_se_models_run(model, params, n_osz):
    lam = np.linspace(500.0, 800.0, 25)
    subs = _substrate()

    psi, delta = _evaluate(model, lam, 60.0, np.array(params), (n_osz, subs))

    _assert_ellipsometry_result(psi, delta, lam)
