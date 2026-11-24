"""Synthetic resource use and cost parameters for the demonstration of the cost-effectiveness analysis.

Every value is simulated. Unit costs are synthetic numbers chosen only to make the example run; they are not
prices of any health system and every output flags them as demonstration values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ttf.economics.config import (
    AnalysisSettings,
    CostDataSource,
    CostItem,
    CostParameter,
    EconomicsConfig,
    EffectivenessConfig,
    ExtrapolationConfig,
    Scenario,
    SensitivityConfig,
    SensitivityParameter,
)

SYNTHETIC_SOURCE = "Synthetic demonstration value (not a real price)"


def simulate_resources(clinical: pd.DataFrame, seed: int = 2026) -> pd.DataFrame:
    """Patient-level resource use and progression linked to the simulated cohort by ``patient_id``."""
    rng = np.random.default_rng(seed)
    n = len(clinical)
    start = pd.to_datetime(clinical["treatment_start_date"])
    end = pd.to_datetime(clinical["last_followup_date"])
    months = np.maximum((end - start).dt.days.to_numpy(float) / 30.4375, 0.1)
    died = clinical["death"].to_numpy(int) == 1
    afa = clinical["treatment"].eq("Afatinib").to_numpy()
    # progression: most deaths are preceded by progression; progression may also be observed in survivors
    frac = rng.uniform(0.35, 0.8, n) * np.where(afa, 1.08, 0.92)
    pfs_m = np.minimum(months * frac, months)
    progressed = np.where(died, rng.random(n) < 0.85, rng.random(n) < 0.45)
    prog_date = start + pd.to_timedelta(np.round(pfs_m * 30.4375), unit="D")
    on_tx = np.where(progressed, pfs_m, months)
    cycles = np.where(afa, np.ceil(on_tx / 0.92), np.minimum(rng.integers(4, 7, n), np.ceil(on_tx / 0.69) + 1))
    admissions = rng.poisson(months * np.where(afa, 0.045, 0.075))
    ward_days = np.array([rng.poisson(5, a).sum() + a for a in admissions])
    icu_days = np.array([rng.poisson(3, rng.binomial(a, 0.1)).sum() for a in admissions])
    return pd.DataFrame({
        "patient_id": clinical["patient_id"].to_numpy(),
        "progression_date": pd.Series(prog_date).where(progressed).dt.strftime("%Y-%m-%d").to_numpy(),
        "treatment_cycles": cycles.astype(int),
        "medical_visits": rng.poisson(months * 1.0),
        "laboratory_tests": rng.poisson(months * 1.4),
        "imaging_studies": rng.poisson(months / 3.0),
        "hospital_admissions": admissions,
        "ward_days": ward_days,
        "icu_days": icu_days,
        "grade3_adverse_events": rng.poisson(np.where(afa, 0.6, 1.1)),
        "post_progression_treatment": (progressed & (rng.random(n) < 0.6)).astype(int),
    })


def _p(name, value, unit, kind="cost", se_frac=0.10, notes=""):
    return CostParameter(name=name, value=value, unit=unit, kind=kind, currency="CLP", price_year=2026, source=SYNTHETIC_SOURCE,
                         country="", notes=notes, distribution="gamma" if kind == "cost" else "beta",
                         se=round(value * se_frac, 6), low=round(value * 0.75, 6), high=round(value * 1.25, 6), synthetic=True)


def demo_economics(resources_filename: str = "demo_nsclc_resources.csv") -> EconomicsConfig:
    params = [
        _p("Afatinib, 28-day supply", 2_800_000, "per 28-day cycle"),
        _p("Platinum-based chemotherapy cycle", 900_000, "per cycle (drugs and administration)"),
        _p("Medical visit", 45_000, "per visit"),
        _p("Laboratory test panel", 25_000, "per test"),
        _p("Imaging study", 180_000, "per study"),
        _p("Ward day", 350_000, "per day"),
        _p("ICU day", 1_400_000, "per day"),
        _p("Grade 3-4 adverse event", 1_200_000, "per event"),
        _p("Second-line treatment course", 6_000_000, "per course"),
        _p("Care after progression", 120_000, "per month alive after progression"),
    ]
    items = [
        CostItem("Afatinib", "treatment", "unit_x_quantity", "treatment_cycles", "Afatinib, 28-day supply", arm="treated", timing="spread"),
        CostItem("Chemotherapy", "treatment", "unit_x_quantity", "treatment_cycles", "Platinum-based chemotherapy cycle",
                 arm="comparator", timing="spread"),
        CostItem("Medical visits", "monitoring", "unit_x_quantity", "medical_visits", "Medical visit", timing="spread"),
        CostItem("Laboratory tests", "monitoring", "unit_x_quantity", "laboratory_tests", "Laboratory test panel", timing="spread"),
        CostItem("Imaging", "monitoring", "unit_x_quantity", "imaging_studies", "Imaging study", timing="spread"),
        CostItem("Ward stay", "hospitalization", "unit_x_quantity", "ward_days", "Ward day", timing="spread"),
        CostItem("ICU stay", "hospitalization", "unit_x_quantity", "icu_days", "ICU day", timing="spread"),
        CostItem("Grade 3-4 adverse events", "adverse_events", "unit_x_quantity", "grade3_adverse_events", "Grade 3-4 adverse event",
                 timing="spread"),
        CostItem("Second-line treatment", "progression", "unit_x_quantity", "post_progression_treatment",
                 "Second-line treatment course", timing="spread"),
        CostItem("Care after progression", "progression", "per_time_post_progression", parameter="Care after progression"),
    ]
    settings = AnalysisSettings(
        enabled=False, objective="Cost per life year gained of first-line afatinib versus platinum-based chemotherapy "
                                 "(demonstration with simulated data)",
        population_description="Adults with EGFR-mutated advanced non-small cell lung cancer (simulated cohort)",
        perspective="healthcare_system", horizon="3y", currency="CLP", price_year=2026,
        cost_discount_rate=3.0, effect_discount_rate=3.0, wtp_thresholds=[10_000_000, 30_000_000])
    sens = SensitivityConfig(
        one_way=[SensitivityParameter(p.name, "cost_parameter", p.name, p.low, p.high) for p in params[:2] + params[5:9]] + [
            SensitivityParameter("Afatinib treatment duration (multiplier)", "item_quantity", "Afatinib", 0.8, 1.2),
            SensitivityParameter("Cost discount rate (%)", "cost_discount", "", 0.0, 5.0),
            SensitivityParameter("Effect discount rate (%)", "effect_discount", "", 0.0, 5.0),
            SensitivityParameter("Effectiveness, afatinib (95% CI)", "effect_treated", "", None, None),
            SensitivityParameter("Effectiveness, chemotherapy (95% CI)", "effect_comparator", "", None, None),
        ],
        two_way=["Afatinib, 28-day supply", "Afatinib treatment duration (multiplier)"],
        psa_enabled=True, psa_simulations=1000, psa_seed=2026,
        scenarios=[
            Scenario("A. 3 years, observed survival", "3-year horizon within the observed follow-up, base costs", horizon="3y"),
            Scenario("B. Lifetime, Weibull", "Lifetime horizon (30 years), Weibull extrapolation, base costs", horizon="lifetime",
                     extrapolation_model="weibull"),
            Scenario("C. Lifetime, log-normal, longer afatinib", "Lifetime horizon, log-normal extrapolation, afatinib duration x 1.2",
                     horizon="lifetime", extrapolation_model="lognormal", item_multipliers={"Afatinib": 1.2}),
        ])
    return EconomicsConfig(
        analysis_settings=settings,
        cost_data=CostDataSource(linked_filename=resources_filename, linked_id_variable="patient_id",
                                 progression_date_variable="progression_date"),
        cost_parameters=params, cost_items=items,
        effectiveness=EffectivenessConfig(measure="life_years", extrapolation=ExtrapolationConfig(enabled=False)),
        sensitivity=sens)
