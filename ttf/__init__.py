"""Target Trial Facilitator (TTF).

A modular engine for reproducible Target Trial Emulation (TTE) analyses of
observational data. The package is organised in independent layers:

* ``ttf.data``        data import, profiling and the processing log
* ``ttf.design``      study design (population, time zero, treatment, outcome)
* ``ttf.adjustment``  confounding adjustment (propensity score, weights, balance)
* ``ttf.outcome``     outcome analysis (Kaplan-Meier, Cox, RMST, binary, continuous)
* ``ttf.sensitivity`` sensitivity and subgroup analyses
* ``ttf.validation``  the analysis validation engine
* ``ttf.reporting``   tables, figures and the automated report
* ``ttf.export``      reproducible scripts (Python, R, Stata)

Every analytical function receives a structured configuration object
(:class:`ttf.config.StudyConfig`) and returns structured results.
"""

from ttf.version import __version__, APP_NAME, APP_ACRONYM, RELEASE_NAME, VERSION_LABEL

__all__ = ["__version__", "APP_NAME", "APP_ACRONYM", "RELEASE_NAME", "VERSION_LABEL"]
