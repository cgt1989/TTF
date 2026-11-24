"""Simulated demonstration data set and configuration.

The data are entirely synthetic. They mimic a multicenter real-world cohort of
patients with EGFR-mutated advanced non-small cell lung cancer who initiated
first-line afatinib or platinum-based chemotherapy. Treatment assignment
depends on baseline prognostic factors (confounding by indication) and the
simulated conditional hazard ratio for afatinib is 0.70.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ttf.config import (
    CensoringConfig,
    CenterConfig,
    CovariateConfig,
    CovariateSpec,
    Criterion,
    DataSourceConfig,
    ExcludedVariable,
    HorizonConfig,
    OutcomeConfig,
    PopulationConfig,
    ReportConfig,
    SensitivityConfig,
    SensitivitySpec,
    StudyConfig,
    SurvivalConfig,
    TimeZeroConfig,
    TreatmentConfig,
    WeightingConfig,
)

TRUE_CONDITIONAL_HR = 0.70


def simulate_nsclc(n: int = 1200, seed: int = 2024) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    center = rng.choice(["H01", "H02", "H03", "H04", "H05"], size=n, p=[0.3, 0.25, 0.2, 0.15, 0.10])
    age = np.clip(rng.normal(64, 10, n), 30, 90).round(0)
    sex = rng.choice(["Female", "Male"], size=n, p=[0.6, 0.4])
    ecog = rng.choice([0, 1, 2, 3], size=n, p=[0.30, 0.45, 0.20, 0.05])
    stage = rng.choice(["IIIB", "IVA", "IVB"], size=n, p=[0.15, 0.45, 0.40])
    mutation = rng.choice(["del19", "L858R", "uncommon"], size=n, p=[0.5, 0.4, 0.1])
    brain_mets = rng.binomial(1, 0.25, n)
    smoking = rng.choice(["Never", "Former", "Current"], size=n, p=[0.6, 0.3, 0.1])
    comorbidity = rng.poisson(1.2, n)
    prior_treatment = rng.binomial(1, 0.06, n)
    egfr_positive = rng.choice(["positive", "negative"], size=n, p=[0.93, 0.07])
    # treatment assignment (confounding by indication)
    lp = (0.4 - 0.04 * (age - 64) - 0.45 * (ecog >= 2) + 0.5 * (mutation == "del19") - 0.6 * (mutation == "uncommon")
          + 0.3 * (sex == "Female") - 0.2 * comorbidity + 0.3 * np.isin(center, ["H01", "H02"]))
    p_afa = 1 / (1 + np.exp(-lp))
    afatinib = rng.binomial(1, p_afa)
    treatment = np.where(afatinib == 1, "Afatinib", "Chemotherapy")
    # a third strategy present in the source data (excluded from this comparison)
    other = rng.random(n) < 0.05
    treatment = np.where(other, "Gefitinib", treatment)
    # dates
    start = pd.Timestamp("2016-01-01")
    dx_offset = rng.integers(0, 6 * 365, n)
    diagnosis = start + pd.to_timedelta(dx_offset, unit="D")
    wait = rng.integers(7, 45, n)
    tx_start = diagnosis + pd.to_timedelta(wait, unit="D")
    # survival times (months) from treatment start
    lh = (np.log(TRUE_CONDITIONAL_HR) * afatinib + 0.025 * (age - 64) + 0.45 * ecog + 0.35 * (stage == "IVB")
          + 0.40 * brain_mets - 0.25 * (mutation == "del19") + 0.35 * (mutation == "uncommon") + 0.10 * comorbidity
          + 0.15 * (smoking == "Current"))
    base_median = 20.0
    lam = np.log(2) / base_median
    shape = 1.1
    u = rng.random(n)
    t_death = (-np.log(u) / (lam ** shape * np.exp(lh))) ** (1 / shape)  # months (Weibull PH)
    t_loss = rng.exponential(120, n)
    death_date = tx_start + pd.to_timedelta(t_death * 30.4375, unit="D")
    loss_date = tx_start + pd.to_timedelta(t_loss * 30.4375, unit="D")
    admin_end = pd.Timestamp("2023-12-31")
    observed_death = (death_date <= loss_date) & (death_date <= admin_end)
    last_fu = pd.Series(np.minimum(np.minimum(death_date.values, loss_date.values), np.datetime64(admin_end)))
    lost = (~observed_death) & (loss_date < admin_end)
    df = pd.DataFrame({
        "patient_id": [f"P{i:05d}" for i in range(1, n + 1)],
        "center": center,
        "age": age.astype(int),
        "sex": sex,
        "ecog": ecog,
        "stage": stage,
        "egfr_status": egfr_positive,
        "egfr_mutation": mutation,
        "brain_metastases": np.where(brain_mets == 1, "Yes", "No"),
        "smoking": smoking,
        "comorbidity_index": comorbidity,
        "prior_systemic_treatment": np.where(prior_treatment == 1, "Yes", "No"),
        "treatment": treatment,
        "diagnosis_date": pd.Series(diagnosis).dt.strftime("%Y-%m-%d"),
        "treatment_start_date": pd.Series(tx_start).dt.strftime("%Y-%m-%d"),
        "death_date": pd.Series(death_date).where(observed_death).dt.strftime("%Y-%m-%d"),
        "death": observed_death.astype(int),
        "last_followup_date": last_fu.dt.strftime("%Y-%m-%d"),
        "lost_to_followup_date": pd.Series(loss_date).where(lost).dt.strftime("%Y-%m-%d"),
        # post-baseline variable: a consequence of treatment that must not enter the propensity score
        "response_3m": rng.choice(["Response", "Stable", "Progression"], size=n, p=[0.45, 0.35, 0.20]),
    })
    # some missing baseline data
    miss = rng.random(n) < 0.03
    df.loc[miss, "ecog"] = np.nan
    miss2 = rng.random(n) < 0.02
    df.loc[miss2, "smoking"] = None
    return df


def demo_config(filename: str = "demo_nsclc.csv") -> StudyConfig:
    covs = [
        CovariateSpec("age", "continuous", "baseline", description="Age at treatment initiation (years)"),
        CovariateSpec("sex", "binary", "baseline", reference_level="Male"),
        CovariateSpec("ecog", "ordinal", "baseline", reference_level=0, description="ECOG performance status at baseline"),
        CovariateSpec("stage", "categorical", "baseline", reference_level="IIIB"),
        CovariateSpec("egfr_mutation", "categorical", "baseline", reference_level="del19"),
        CovariateSpec("brain_metastases", "binary", "baseline", reference_level="No"),
        CovariateSpec("smoking", "categorical", "baseline", reference_level="Never"),
        CovariateSpec("comorbidity_index", "continuous", "baseline"),
        CovariateSpec("center", "categorical", "baseline", reference_level="H01"),
    ]
    return StudyConfig(
        title="First-line afatinib versus platinum-based chemotherapy in EGFR-mutated advanced NSCLC (simulated data)",
        data=DataSourceConfig(filename=filename, id_variable="patient_id"),
        population=PopulationConfig(criteria=[
            Criterion("age", ">=", 18, "inclusion", "Age ≥ 18 years"),
            Criterion("ecog", "<=", 2, "inclusion", "ECOG performance status ≤ 2"),
            Criterion("egfr_status", "==", "positive", "inclusion", "EGFR mutation positive"),
            Criterion("prior_systemic_treatment", "==", "Yes", "exclusion", "Prior systemic treatment"),
        ], description="Adults with EGFR-mutated advanced NSCLC starting first-line systemic treatment"),
        time_zero=TimeZeroConfig("treatment_start", "treatment_start_date", "Date of initiation of first-line treatment"),
        treatment=TreatmentConfig("treatment", "Afatinib", "Chemotherapy", "Afatinib", "Chemotherapy",
                                  start_date_variable="treatment_start_date",
                                  description="Initiation of first-line afatinib", comparator_description="Initiation of first-line platinum-based chemotherapy"),
        outcome=OutcomeConfig(type="time_to_event", name="Overall survival", description="Death from any cause",
                              input_mode="dates", event_date_variable="death_date", event_indicator_variable="death",
                              event_indicator_value=1, time_unit="months"),
        censoring=CensoringConfig(last_followup_variable="last_followup_date", loss_to_followup_variable="lost_to_followup_date",
                                  administrative_end_date="2023-12-31"),
        horizon=HorizonConfig(max_followup=60, rmst_tau=[24, 36], primary_tau=24, time_points=[6, 12, 24, 36, 48, 60]),
        covariates=CovariateConfig(covs, [
            ExcludedVariable("egfr_status", "other", "Eligibility criterion: constant (all positive) in the eligible population"),
            ExcludedVariable("prior_systemic_treatment", "other", "Exclusion criterion: constant in the eligible population"),
            ExcludedVariable("diagnosis_date", "redundant", "Calendar date; disease stage and ECOG capture baseline severity"),
            ExcludedVariable("response_3m", "post_treatment", "Measured 3 months after treatment initiation"),
        ]),
        weighting=WeightingConfig("stabilized_iptw", "ATE", "none"),
        survival=SurvivalConfig(ties="efron", variance="robust", n_bootstrap=200, km_subgroup_variable="sex"),
        center=CenterConfig("center"),
        sensitivity=SensitivityConfig([
            SensitivitySpec("Unadjusted", "unadjusted"),
            SensitivitySpec("Overlap weighting (ATO)", "weighting_method", {"method": "overlap"}),
            SensitivitySpec("Stabilized IPTW, truncation 1st/99th percentile", "truncation", {"truncation": "p1_99"}),
            SensitivitySpec("Horizon 36 months", "horizon", {"max_followup": 36}),
            SensitivitySpec("Cox stratified by center", "stratify_center"),
            SensitivitySpec("Subgroup by sex", "subgroup", {"variable": "sex", "levels": ["Female", "Male"]}, True),
        ]),
        report=ReportConfig(language="es", title="Afatinib versus quimioterapia en CPNM EGFR+ (datos simulados)"),
    )


def demo_psm_config(filename: str = "demo_nsclc.csv") -> StudyConfig:
    """Demonstration analysis with propensity score matching as the primary adjustment method.

    The simulated cohort has almost two treated participants per comparator, so 1:1 matching without
    replacement would leave about half of the treated participants unmatched. Matching is therefore done
    with replacement (caliper 0.2 SD of the logit of the PS) and inference relies on the bootstrap, which
    repeats the matching in every replicate.
    """
    c = demo_config(filename)
    w = c.weighting
    w.method, w.estimand = "matching", "ATT"
    w.matching_ratio, w.matching_caliper, w.matching_replacement, w.matching_order = 1, 0.2, True, "largest"
    c.survival.variance = "bootstrap"
    c.sensitivity.analyses = [
        SensitivitySpec("Sin ajustar", "unadjusted"),
        SensitivitySpec("Pesos ATT (mismo estimando)", "weighting_method", {"method": "att"}),
        SensitivitySpec("IPTW estabilizada (ATE)", "weighting_method", {"method": "stabilized_iptw"}),
        SensitivitySpec("Horizonte de 36 meses", "horizon", {"max_followup": 36}),
        SensitivitySpec("Cox estratificado por centro", "stratify_center"),
        SensitivitySpec("Subgrupos por sexo", "subgroup", {"variable": "sex", "levels": ["Female", "Male"]}, True),
    ]
    c.report.title = "Afatinib versus quimioterapia en CPNM EGFR+ con emparejamiento por propensity score (datos simulados)"
    return c


def demo_cea_config(filename: str = "demo_nsclc.csv", resources_filename: str = "demo_nsclc_resources.csv") -> StudyConfig:
    """Demonstration analysis followed by a cost-effectiveness analysis (Step 12) with synthetic costs.

    Resource use and progression come from a separate simulated file linked by ``patient_id``; unit costs are
    synthetic demonstration values, flagged as such in every output.
    """
    from ttf.economics.demo import demo_economics

    c = demo_config(filename)
    c.economics = demo_economics(resources_filename)
    c.economics.analysis_settings.enabled = True
    return c
