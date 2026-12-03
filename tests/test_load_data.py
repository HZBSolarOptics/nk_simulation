import numpy as np

import load_data


def test_load_subs_is_independent_of_working_directory(tmp_path, monkeypatch):
    lam_ref, real_ref, imag_ref = load_data.load_subs('c_Si')

    monkeypatch.chdir(tmp_path)
    lam, real, imag = load_data.load_subs('c_Si')

    assert np.array_equal(lam, lam_ref)
    assert np.array_equal(real, real_ref)
    assert np.array_equal(imag, imag_ref)
