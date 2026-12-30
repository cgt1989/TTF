"""Configuration of the cost-effectiveness analysis (CEA) that follows a target trial emulation.

The economic evaluation is kept apart from the clinical analysis: it never changes the target trial
emulation and only reads its results. The configuration is split into separate blocks, which keeps the
structure open to other types of economic evaluation in later versions (only CEA is implemented):

* ``analysis_settings``          perspective, time horizon, currency, discounting, thresholds
* ``cost_data``                  where the patient-level resource use and costs come from
* ``cost_parameters``            unit costs and other parameters, with their source and uncertainty
* ``cost_items``                 how each cost component is computed from data and parameters
* ``effectiveness``              clinical effectiveness measure and survival extrapolation
* ``sensitivity``                deterministic (one-way, two-way), probabilistic and scenario settings

Effectiveness is always a clinically observable outcome (survival time, life years, events avoided or
another clinical measure). Quality-adjusted outcomes and model-based evaluations are out of scope.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: Evaluation types; only cost-effectiveness analysis is implemented.
EVALUATION_TYPES = ("cea",)

PERSPECTIVES = ("healthcare_system", "healthcare_provider", "payer", "societal", "patient")

#: Cost categories. Medical categories follow the structure requested for the patient-level cost data.
COST_CATEGORIES = ("treatment", "monitoring", "hospitalization", "adverse_events", "progression", "other_medical",
                   "out_of_pocket", "travel", "productivity", "informal_care", "custom")
MEDICAL_CATEGORIES = ("treatment", "monitoring", "hospitalization", "adverse_events", "progression", "other_medical")

#: Categories that can be entered under each perspective. TTF does not judge which perspective is appropriate.
PERSPECTIVE_CATEGORIES = {
    "healthcare_system": MEDICAL_CATEGORIES + ("custom",),
    "healthcare_provider": MEDICAL_CATEGORIES + ("custom",),
    "payer": MEDICAL_CATEGORIES + ("custom",),
    "societal": COST_CATEGORIES,
    "patient": ("out_of_pocket", "travel", "productivity", "informal_care", "custom"),
}

HORIZONS = ("1y", "3y", "5y", "10y", "lifetime", "custom", "observed")
HORIZON_YEARS = {"1y": 1.0, "3y": 3.0, "5y": 5.0, "10y": 10.0}
#: Currencies offered in the interface; the first one is the default.
CURRENCIES = ("USD", "CLP", "EUR", "GBP", "custom")

#: How a cost item is computed.
#: * ``patient_value``        observed cost per patient in a data variable
#: * ``unit_x_quantity``      unit cost parameter x quantity per patient in a data variable (units, cycles, days...)
#: * ``per_patient``          unit cost parameter x fixed quantity parameter for every patient of the arm(s)
#: * ``per_time_alive``       cost per time unit x (discounted) expected time alive within the horizon
#: * ``per_time_progression_free``  cost per time unit x expected progression-free time
#: * ``per_time_post_progression``  cost per time unit x expected time alive after progression
COST_MODES = ("patient_value", "unit_x_quantity", "per_patient", "per_time_alive", "per_time_progression_free",
              "per_time_post_progression")
COST_ARMS = ("both", "treated", "comparator")
#: Timing of patient-level costs, used for discounting and for costs beyond the horizon.
COST_TIMINGS = ("time_zero", "spread")

PARAMETER_KINDS = ("cost", "probability", "quantity", "relative_effect", "other")
DISTRIBUTIONS = ("fixed", "gamma", "beta", "normal", "lognormal")
DEFAULT_DISTRIBUTION = {"cost": "gamma", "probability": "beta", "quantity": "normal", "relative_effect": "lognormal",
                        "other": "normal"}

EFFECT_MEASURES = ("overall_survival", "life_years", "rmst", "pfs", "pf_life_years", "deaths_avoided",
                   "progressions_avoided", "hospitalizations_avoided", "adverse_events_avoided", "custom")
SURVIVAL_MEASURES = ("overall_survival", "life_years", "rmst")
PFS_MEASURES = ("pfs", "pf_life_years", "progressions_avoided")
COUNT_MEASURES = ("hospitalizations_avoided", "adverse_events_avoided")

SURVIVAL_MODELS = ("exponential", "weibull", "gompertz", "lognormal", "loglogistic", "gengamma")
#: Proportional hazards models, which allow the treated curve to be derived from the comparator curve and the HR.
PH_MODELS = ("exponential", "weibull", "gompertz")
EXTRAPOLATION_APPROACHES = ("parametric", "km_then_parametric")
TREATED_CURVE = ("separate", "comparator_hr")

SENSITIVITY_TARGETS = ("cost_parameter", "item_quantity", "cost_discount", "effect_discount", "effect_treated",
                       "effect_comparator", "horizon_years")
PSA_SIZES = (1000, 5000, 10000, 50000)


@dataclass
class CurrencyConversion:
    """Conversion of amounts in ``currency`` to the analysis currency (analysis units per unit of ``currency``)."""
    currency: str = ""
    rate: float | None = None
    source: str = ""


@dataclass
class InflationAdjustment:
    """Factor that updates amounts of ``price_year`` to the analysis price year (for example, a CPI ratio)."""
    price_year: int | None = None
    factor: float | None = None
    source: str = ""


@dataclass
class AnalysisSettings:
    enabled: bool = False
    evaluation_type: str = "cea"
    objective: str = ""
    population_description: str = ""
    perspective: str = "healthcare_system"
    horizon: str = "observed"
    horizon_custom_years: float | None = None
    #: Upper limit of a lifetime horizon (years from time zero); extrapolation is required.
    lifetime_years: float = 30.0
    currency: str = "USD"
    currency_custom: str = ""
    price_year: int | None = None
    conversions: list[CurrencyConversion] = field(default_factory=list)
    inflation: list[InflationAdjustment] = field(default_factory=list)
    #: Annual discount rates in percent. ``None`` means "not specified": TTF never assumes a rate.
    cost_discount_rate: float | None = None
    effect_discount_rate: float | None = None
    #: Willingness-to-pay thresholds (currency per unit of effectiveness); none is assumed.
    wtp_thresholds: list[float] = field(default_factory=list)

    @property
    def currency_code(self) -> str:
        return (self.currency_custom or "custom") if self.currency == "custom" else self.currency

    def horizon_years(self) -> float | None:
        """Horizon in years; ``None`` for the observed follow-up."""
        if self.horizon in HORIZON_YEARS:
            return HORIZON_YEARS[self.horizon]
        if self.horizon == "custom":
            return self.horizon_custom_years
        if self.horizon == "lifetime":
            return self.lifetime_years
        return None


@dataclass
class CostDataSource:
    """Patient-level resource use and costs: columns of the analysis data set or of a linked file."""
    linked_filename: str = ""
    linked_sha256: str = ""
    #: Identifier used to link the file to the participants of the emulated trial (defaults to the data set ID).
    linked_id_variable: str = ""
    #: Date of progression (for progression-free survival); the date format is detected from the data.
    progression_date_variable: str | None = None
    progression_indicator_variable: str | None = None
    progression_indicator_value: str = "1"


@dataclass
class CostParameter:
    """A unit cost or other economic parameter, with the information needed to trace and vary it."""
    name: str = ""
    value: float | None = None
    unit: str = ""
    kind: str = "cost"
    currency: str = ""
    price_year: int | None = None
    source: str = ""
    publication: str = ""
    author: str = ""
    year: int | None = None
    doi: str = ""
    url: str = ""
    country: str = ""
    notes: str = ""
    #: Uncertainty: standard error for the probabilistic analysis and range for the deterministic analysis.
    distribution: str = ""
    se: float | None = None
    low: float | None = None
    high: float | None = None
    #: Synthetic values are allowed only in the demonstration and are flagged in every output.
    synthetic: bool = False


@dataclass
class CostItem:
    name: str = ""
    category: str = "treatment"
    mode: str = "patient_value"
    variable: str | None = None
    parameter: str | None = None
    quantity_parameter: str | None = None
    arm: str = "both"
    timing: str = "time_zero"
    #: Currency and price year of patient-level values (``patient_value`` items).
    currency: str = ""
    price_year: int | None = None
    notes: str = ""


@dataclass
class ExtrapolationConfig:
    enabled: bool = False
    #: Chosen by the user after comparing the fits; never selected automatically.
    model: str | None = None
    approach: str = "parametric"
    treated_curve: str = "separate"


@dataclass
class EffectivenessConfig:
    measure: str = "life_years"
    #: RMST horizon in the time unit of the emulated trial (``rmst`` measure); defaults to the economic horizon.
    rmst_tau: float | None = None
    custom_variable: str | None = None
    custom_label: str = ""
    custom_higher_is_better: bool = True
    count_variable: str | None = None
    extrapolation: ExtrapolationConfig = field(default_factory=ExtrapolationConfig)


@dataclass
class SensitivityParameter:
    """A quantity varied in the deterministic analyses (``low`` and ``high`` values)."""
    label: str = ""
    target: str = "cost_parameter"
    #: Parameter name (``cost_parameter``) or cost item name (``item_quantity``, as a multiplier).
    reference: str = ""
    low: float | None = None
    high: float | None = None


@dataclass
class Scenario:
    name: str = ""
    description: str = ""
    horizon: str | None = None
    horizon_custom_years: float | None = None
    extrapolation_model: str | None = None
    extrapolation_approach: str | None = None
    cost_discount_rate: float | None = None
    effect_discount_rate: float | None = None
    #: Multipliers of cost items by name (for example, an alternative treatment duration or cost structure).
    item_multipliers: dict = field(default_factory=dict)
    parameter_values: dict = field(default_factory=dict)


@dataclass
class SensitivityConfig:
    one_way: list[SensitivityParameter] = field(default_factory=list)
    two_way: list[str] = field(default_factory=list)
    two_way_steps: int = 5
    psa_enabled: bool = False
    psa_simulations: int = 1000
    psa_seed: int = 2026
    #: Sampling uncertainty of the clinical data (costs and effects of the emulated trial) in the PSA.
    psa_sampling: bool = True
    ceac_max_wtp: float | None = None
    scenarios: list[Scenario] = field(default_factory=list)


@dataclass
class EconomicsConfig:
    analysis_settings: AnalysisSettings = field(default_factory=AnalysisSettings)
    cost_data: CostDataSource = field(default_factory=CostDataSource)
    cost_parameters: list[CostParameter] = field(default_factory=list)
    cost_items: list[CostItem] = field(default_factory=list)
    effectiveness: EffectivenessConfig = field(default_factory=EffectivenessConfig)
    sensitivity: SensitivityConfig = field(default_factory=SensitivityConfig)

    @property
    def enabled(self) -> bool:
        return self.analysis_settings.enabled

    def parameter(self, name: str | None) -> CostParameter | None:
        return next((p for p in self.cost_parameters if p.name == name), None) if name else None

    def unconverted_currencies(self) -> list[str]:
        """Currencies of the cost parameters and observed costs that lack a rate to the analysis currency."""
        s = self.analysis_settings
        used = [p.currency for p in self.cost_parameters if p.kind == "cost"]
        used += [i.currency for i in self.cost_items if i.mode == "patient_value"]
        rated = {c.currency for c in s.conversions if c.rate is not None}
        return [c for c in dict.fromkeys(used) if c and c not in (s.currency_code, s.currency) and c not in rated]

    def item(self, name: str) -> CostItem | None:
        return next((i for i in self.cost_items if i.name == name), None)
