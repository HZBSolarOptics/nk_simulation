import os

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip('PyQt5')
pytest.importorskip('pyqtgraph')

from PyQt5 import QtWidgets

import GUI


@pytest.fixture(scope='module')
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def settings(app, monkeypatch):
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', lambda *args, **kwargs: None)
    window = GUI.Settings()
    yield window
    window.hide()


def _select_model(settings, name):
    index = settings.list_model.findText(name)
    assert index >= 0
    settings.list_model.setCurrentIndex(index)


def test_cauchy_terms_are_numeric(settings):
    _select_model(settings, 'Cauchy')
    settings.cauchy_T2.setChecked(True)
    settings.cauchy_T3.setChecked(True)

    settings.inputs()

    model = settings.model_inputs['Cauchy']
    assert all(isinstance(value, (int, float)) for value in model['params'])
    assert len(model['params']) == len(model['labels'])
    assert model['n_osz'] == 3


def test_sellmeier_terms_are_numeric(settings):
    _select_model(settings, 'Sellmeier')
    settings.SM_T2.setChecked(True)
    settings.SM_T3.setChecked(True)

    settings.inputs()

    model = settings.model_inputs['Sellmeier']
    assert all(isinstance(value, (int, float)) for value in model['params'])
    assert len(model['params']) == len(model['labels'])
    assert model['n_osz'] == 3
    assert model['labels'][:3] == ['ε_inf', 'B_1', 'C_1']
