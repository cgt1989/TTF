"""Structured configuration of a Target Trial Emulation analysis.

The configuration is the single source of truth for every analytical decision.
Each analysis layer receives the relevant section of :class:`StudyConfig` and
never reads user interface state directly. The configuration serialises to
JSON, which makes every analysis reproducible and auditable.

Mapping to the conceptual objects of the specification::

    study_design          -> population, time_zero, horizon, center
    treatment_definition  -> treatment
    outcome_definition    -> outcome, censoring
    covariate_definition  -> covariates
    ps_model              -> propensity_score
    weighting_method      -> weighting
    survival_model        -> survival
    sensitivity_analysis  -> sensitivity, multiverse
    economic_evaluation   -> economics (cost-effectiveness analysis, see ttf.economics.config)
"""

from __future__ import annotations

import copy
import dataclasses
import datetime as _dt
import json
import typing
from dataclasses import dataclass, field
from typing import Any, Optional

from ttf.economics.config import EconomicsConfig
from ttf.version import __version__

# ---------------------------------------------------------------------------
# Controlled vocabularies
# ---------------------------------------------------------------------------

VARIABLE_TYPES = ("continuous", "binary", "categorical", "ordinal", "date", "identifier", "text")
COVARIATE_TYPES = ("continuous", "binary", "categorical", "ordinal")
COVARIATE_TIMING = ("baseline", "post_baseline", "unknown")
#: Reasons for not adjusting for an available variable (the justification is optional).
EXCLUSION_REASONS = ("not_confounder", "mediator", "collider", "post_treatment", "instrument", "redundant",
                     "insufficient_information", "not_baseline", "other")
CRITERION_OPERATORS = ("==", "!=", ">", ">=", "<", "<=", "in", "not_in", "between", "is_missing", "not_missing")
TIME_ZERO_DEFINITIONS = ("treatment_start", "diagnosis", "eligibility", "intervention", "custom")
OUTCOME_TYPES = ("time_to_event", "binary", "continuous")
OUTCOME_INPUT_MODES = ("dates", "precomputed")
TIME_UNITS = ("days", "weeks", "months", "years")
DAYS_PER_UNIT = {"days": 1.0, "weeks": 7.0, "months": 365.25 / 12.0, "years": 365.25}
PS_METHODS = ("logistic",)
PS_METHODS_PLANNED = ("super_learner", "gbm", "random_forest")
MISSING_STRATEGIES = ("complete_case", "missing_indicator")
WEIGHTING_METHODS = ("iptw", "stabilized_iptw", "overlap", "att", "matching", "none")
WEIGHTING_METHODS_PLANNED = ("ipwra", "aipw")
MATCHING_ORDERS = ("largest", "smallest", "data")
ESTIMANDS = ("ATE", "ATT", "ATO")
TRUNCATION_OPTIONS = ("none", "p1_99", "p2.5_97.5", "p5_95", "custom")
PS_TRIMMING_OPTIONS = ("none", "symmetric", "custom")
TIES_METHODS = ("efron", "breslow")
VARIANCE_METHODS = ("robust", "bootstrap")
KM_CONF_TYPES = ("log-log", "log", "plain")
PH_TRANSFORMS = ("km", "rank", "identity", "log")
SENSITIVITY_TYPES = (
    "unadjusted",
    "weighting_method",
    "truncation",
    "ps_trimming",
    "ps_covariates",
    "horizon",
    "subgroup",
    "exclude_level",
    "restrict_centers",
    "leave_one_center_out",
    "restrict",
    "stratify_center",
    "missing_strategy",
)

#: Estimand implied by each weighting method.
METHOD_ESTIMAND = {
    "iptw": "ATE",
    "stabilized_iptw": "ATE",
    "overlap": "ATO",
    "att": "ATT",
    "matching": "ATT",
    "none": None,
}

TRUNCATION_PERCENTILES = {
    "none": None,
    "p1_99": (1.0, 99.0),
    "p2.5_97.5": (2.5, 97.5),
    "p5_95": (5.0, 95.0),
}


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


@dataclass
class DataSourceConfig:
    """Description of the source data set. The original data are never modified."""

    filename: str = ""
    sha256: str = ""
    n_rows: int = 0
    n_columns: int = 0
    sheet: Optional[str] = None
    id_variable: Optional[str] = None
    #: Manual corrections of the automatically inferred variable types.
    variable_types: dict[str, str] = field(default_factory=dict)
    #: Date format detected (or declared) for each date variable (strftime syntax).
    date_formats: dict[str, str] = field(default_factory=dict)
    #: Free-text descriptions of variables (data dictionary).
    descriptions: dict[str, str] = field(default_factory=dict)


@dataclass
class Criterion:
    """One eligibility criterion. ``kind='exclusion'`` removes rows meeting the condition."""

    variable: str = ""
    operator: str = "=="
    value: Any = None
    kind: str = "inclusion"
    label: str = ""


@dataclass
class PopulationConfig:
    criteria: list[Criterion] = field(default_factory=list)
    description: str = ""


@dataclass
class TimeZeroConfig:
    definition: str = "treatment_start"
    date_variable: Optional[str] = None
    description: str = ""
    #: Whether the same time zero definition applies to every treatment strategy.
    common_to_all_strategies: bool = True


@dataclass
class TreatmentConfig:
    variable: Optional[str] = None
    treated_level: Any = None
    comparator_level: Any = None
    treated_label: str = ""
    comparator_label: str = ""
    #: Optional date of treatment initiation, used to detect immortal time.
    start_date_variable: Optional[str] = None
    grace_period_days: float = 0.0
    description: str = ""
    comparator_description: str = ""


@dataclass
class OutcomeConfig:
    type: str = "time_to_event"
    name: str = ""
    description: str = ""
    input_mode: str = "dates"
    # --- dates mode -------------------------------------------------------
    event_date_variable: Optional[str] = None
    event_indicator_variable: Optional[str] = None
    event_indicator_value: Any = 1
    # --- precomputed mode -------------------------------------------------
    time_variable: Optional[str] = None
    time_variable_unit: str = "months"
    # --- binary / continuous outcomes ------------------------------------
    variable: Optional[str] = None
    binary_event_value: Any = 1
    # --- common ------------------------------------------------------------
    time_unit: str = "months"
    #: 'block' stops the analysis when negative follow-up exists; 'exclude' removes those rows (logged).
    negative_time_handling: str = "block"


@dataclass
class CensoringRule:
    variable: str = ""
    label: str = ""


@dataclass
class CensoringConfig:
    last_followup_variable: Optional[str] = None
    loss_to_followup_variable: Optional[str] = None
    administrative_end_date: Optional[str] = None
    other_rules: list[CensoringRule] = field(default_factory=list)


@dataclass
class HorizonConfig:
    #: Maximum follow-up (in ``outcome.time_unit``); administrative censoring is applied beyond it.
    max_followup: Optional[float] = None
    rmst_tau: list[float] = field(default_factory=list)
    primary_tau: Optional[float] = None
    #: Time points for survival probabilities and number-at-risk tables.
    time_points: list[float] = field(default_factory=list)


@dataclass
class CovariateSpec:
    name: str = ""
    type: str = "continuous"
    timing: str = "unknown"
    reference_level: Any = None
    #: For ordinal covariates: 'categorical' (indicator coding) or 'linear' (numeric score).
    ordinal_coding: str = "categorical"
    measurement_date_variable: Optional[str] = None
    description: str = ""
    rationale: str = ""


@dataclass
class ExcludedVariable:
    """An available variable deliberately left out of the adjustment set, with an optional justification."""

    name: str = ""
    reason: str = ""
    note: str = ""


@dataclass
class CovariateConfig:
    covariates: list[CovariateSpec] = field(default_factory=list)
    #: Variables classified as "not used in the adjustment". Together with ``covariates`` they record the
    #: causal reasoning behind the adjustment set (and the DAG drawn from it).
    excluded: list[ExcludedVariable] = field(default_factory=list)

    @property
    def excluded_names(self) -> list[str]:
        return [e.name for e in self.excluded]

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.covariates]

    def get(self, name: str) -> Optional[CovariateSpec]:
        for c in self.covariates:
            if c.name == name:
                return c
        return None


@dataclass
class PropensityScoreConfig:
    method: str = "logistic"
    missing_data: str = "complete_case"
    max_iter: int = 100


@dataclass
class WeightingConfig:
    method: str = "stabilized_iptw"
    estimand: str = "ATE"
    truncation: str = "none"
    truncation_lower: Optional[float] = None
    truncation_upper: Optional[float] = None
    ps_trimming: str = "none"
    ps_trim_lower: Optional[float] = None
    ps_trim_upper: Optional[float] = None
    #: Propensity score matching (method = "matching"): comparators per treated participant, caliper in
    #: pooled standard deviations of the logit(PS) (None = no caliper), matching with replacement and
    #: order in which treated participants are matched ("largest" PS first, "smallest" first or "data" order).
    matching_ratio: int = 1
    matching_caliper: Optional[float] = 0.2
    matching_replacement: bool = False
    matching_order: str = "largest"


@dataclass
class SurvivalConfig:
    ties: str = "efron"
    variance: str = "robust"
    n_bootstrap: int = 200
    bootstrap_seed: int = 20240101
    confidence_level: float = 0.95
    km_conf_type: str = "log-log"
    ph_transform: str = "km"
    stratify_by_center: bool = False
    #: Cluster-robust (sandwich) variance with the center as cluster, for Cox and RMST.
    cluster_by_center: bool = False
    #: Kaplan-Meier curves by subgroup (descriptive): variable and, for numeric variables, cut points
    #: (empty = quantile groups, see ``km_subgroup_groups``).
    km_subgroup_variable: Optional[str] = None
    km_subgroup_cutpoints: list[float] = field(default_factory=list)
    km_subgroup_groups: int = 3


@dataclass
class CenterConfig:
    variable: Optional[str] = None
    min_participants: int = 20
    min_events: int = 5


@dataclass
class MultiverseConfig:
    """Multiverse of target trials: methodological decisions varied jointly.

    Each list holds the alternative values of one decision. An empty list keeps the decision fixed
    at the value of the primary analysis, and the primary value is always part of the grid.
    """

    enabled: bool = False
    weighting_methods: list[str] = field(default_factory=list)
    truncations: list[str] = field(default_factory=list)
    #: Symmetric propensity score trimming thresholds a (keep a <= PS <= 1 - a); 0 means no trimming.
    trimming_levels: list[float] = field(default_factory=list)
    #: Covariates that are included in some specifications and excluded in others.
    optional_covariates: list[str] = field(default_factory=list)
    #: Positions (0-based) of eligibility criteria that are applied in some specifications only.
    optional_criteria: list[int] = field(default_factory=list)
    missing_strategies: list[str] = field(default_factory=list)
    #: Maximum follow-up alternatives in the analysis time unit; 0 means no truncation.
    horizons: list[float] = field(default_factory=list)
    stratify_center: list[bool] = field(default_factory=list)
    max_specifications: int = 300
    seed: int = 20240101


@dataclass
class SensitivitySpec:
    label: str = ""
    type: str = "weighting_method"
    params: dict[str, Any] = field(default_factory=dict)
    exploratory: bool = False


@dataclass
class SensitivityConfig:
    analyses: list[SensitivitySpec] = field(default_factory=list)


@dataclass
class ReportConfig:
    language: str = "es"
    title: str = ""
    investigators: str = ""
    data_source_description: str = ""
    target_trial_rationale: str = ""


@dataclass
class ValidationThresholds:
    smd_threshold: float = 0.10
    ps_extreme_low: float = 0.025
    ps_extreme_high: float = 0.975
    max_weight_warning: float = 10.0
    ess_fraction_warning: float = 0.5
    min_group_size: int = 30
    group_ratio_warning: float = 5.0
    min_events_total: int = 10
    min_events_per_group: int = 5
    min_category_count: int = 5
    high_missing_fraction: float = 0.20
    ps_parameters_per_subject: float = 10.0
    ph_alpha: float = 0.05


@dataclass
class StudyConfig:
    app_version: str = __version__
    created_at: str = ""
    title: str = ""
    data: DataSourceConfig = field(default_factory=DataSourceConfig)
    population: PopulationConfig = field(default_factory=PopulationConfig)
    time_zero: TimeZeroConfig = field(default_factory=TimeZeroConfig)
    treatment: TreatmentConfig = field(default_factory=TreatmentConfig)
    outcome: OutcomeConfig = field(default_factory=OutcomeConfig)
    censoring: CensoringConfig = field(default_factory=CensoringConfig)
    horizon: HorizonConfig = field(default_factory=HorizonConfig)
    covariates: CovariateConfig = field(default_factory=CovariateConfig)
    propensity_score: PropensityScoreConfig = field(default_factory=PropensityScoreConfig)
    weighting: WeightingConfig = field(default_factory=WeightingConfig)
    survival: SurvivalConfig = field(default_factory=SurvivalConfig)
    center: CenterConfig = field(default_factory=CenterConfig)
    sensitivity: SensitivityConfig = field(default_factory=SensitivityConfig)
    multiverse: MultiverseConfig = field(default_factory=MultiverseConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    thresholds: ValidationThresholds = field(default_factory=ValidationThresholds)
    #: Optional cost-effectiveness analysis (Step 12); it never changes the clinical analysis.
    economics: EconomicsConfig = field(default_factory=EconomicsConfig)

    # -- serialisation -----------------------------------------------------
    def to_dict(self) -> dict:
        return _to_jsonable(dataclasses.asdict(self))

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "StudyConfig":
        return _from_dict(cls, d or {})

    @classmethod
    def from_json(cls, s: str) -> "StudyConfig":
        return cls.from_dict(json.loads(s))

    def copy(self) -> "StudyConfig":
        return copy.deepcopy(self)

    def stamp(self) -> "StudyConfig":
        """Record the creation time and software version."""
        self.created_at = _dt.datetime.now().isoformat(timespec="seconds")
        self.app_version = __version__
        return self


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_jsonable(obj: Any) -> Any:
    """Convert numpy / pandas scalars to plain Python values."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            return obj.item()
        except Exception:  # pragma: no cover
            return str(obj)
    if isinstance(obj, (_dt.date, _dt.datetime)):
        return obj.isoformat()
    return obj


def _from_dict(cls: type, d: dict) -> Any:
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in d:
            continue
        kwargs[f.name] = _coerce(hints[f.name], d[f.name])
    return cls(**kwargs)


def _coerce(tp: Any, value: Any) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if value is None:
        return None
    if origin is typing.Union:
        non_none = [a for a in args if a is not type(None)]
        return _coerce(non_none[0], value) if non_none else value
    if dataclasses.is_dataclass(tp) and isinstance(value, dict):
        return _from_dict(tp, value)
    if origin in (list, typing.List) and args:
        return [_coerce(args[0], v) for v in value]
    if origin in (dict, typing.Dict):
        return dict(value)
    return value


def estimand_for_method(method: str) -> Optional[str]:
    return METHOD_ESTIMAND.get(method)
