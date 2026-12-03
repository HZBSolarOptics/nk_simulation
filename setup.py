# -*- coding: utf-8 -*-
"""
Created on Sat Feb 24 23:14:41 2024

@author: a4246
"""

from setuptools import setup

setup(
    name='nk-simulation',
    version='1.0.0',
    description=(
        'Prediction of the refractive index n and extinction coefficient k '
        'of thin films on a single-layer substrate from R/T spectroscopy '
        'and/or ellipsometry data.'
    ),
    url='https://github.com/HZBSolarOptics/nk_simulation',
    python_requires='>=3.9',
    packages=['tmm'],
    py_modules=[
        'Calculation',
        'dielectric_models',
        'fit_TL',
        'fit_TLD',
        'fit_cauchy',
        'fit_sellmeier',
        'load_data',
        'GUI',
    ],
    install_requires=[
        'numpy>=1.24',
        'scipy>=1.10',
        'PyQt5>=5.15',
        'pyqtgraph>=0.13',
    ],
)
