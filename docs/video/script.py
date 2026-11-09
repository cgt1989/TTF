"""Narration script of the TTF demonstration video.

Each segment is a list of sentences. A sentence is both the unit of speech synthesis and the unit of
subtitle timing, so the subtitles always match the audio exactly. Only statements that the application
displays on screen are narrated; the numbers come from the simulated demonstration cohort.
"""

SEGMENTS = {
    "title": [
        "Target Trial Facilitator, or TTF, is a web application for the reproducible analysis of observational "
        "studies through target trial emulation.",
        "This video follows the application from data import to the final report, using the simulated "
        "demonstration cohort that is distributed with the software.",
    ],
    "welcome": [
        "When TTF opens, a welcome window summarizes its capabilities: explicit design of the target trial, "
        "causal classification of covariates, propensity score methods, survival analysis, cost-effectiveness "
        "analysis, and reproducible scripts in Python, R and Stata.",
    ],
    "guide": [
        "The workflow is organized as a sequence of steps, listed on the left, and the interface is available "
        "in English and Spanish.",
        "Step zero explains how to prepare the data: one row per participant, a binary treatment indicator, "
        "the outcome with its dates, and covariates measured at or before time zero.",
    ],
    "data": [
        "In Step 1, we load the simulated demonstration cohort. It represents adults with EGFR-mutated advanced "
        "non-small cell lung cancer who started first-line treatment with either afatinib or platinum-based "
        "chemotherapy.",
        "The cohort contains 1,200 participants and 20 variables. TTF infers variable types, reports missing "
        "data and stores a SHA-256 fingerprint of the file. The source data are never modified, and every "
        "transformation is recorded in a processing log.",
    ],
    "population": [
        "Step 2 defines the eligibility criteria of the target trial. We include adults aged 18 years or older "
        "with an ECOG performance status of 2 or less and a positive EGFR mutation, and we exclude participants "
        "with prior systemic treatment.",
        "The participant flow diagram is updated in real time. From 1,200 records, 929 participants remain "
        "eligible, 607 in the afatinib strategy and 322 in the chemotherapy strategy.",
        "The application also reports that 35 participants with a missing ECOG value were excluded, so that the "
        "researcher can verify this decision.",
    ],
    "timezero": [
        "Step 3 sets time zero at the date of treatment initiation for both strategies. Aligning eligibility, "
        "assignment and the start of follow-up prevents immortal time bias, and the application checks this "
        "alignment.",
    ],
    "treatment": [
        "Step 4 specifies the treatment and comparator strategies, and reports the size of each group.",
    ],
    "outcome": [
        "Step 5 defines the outcome as overall survival, computed from dates, with censoring at the last "
        "follow-up or at loss to follow-up. Negative follow-up times are never accepted silently.",
    ],
    "covariates": [
        "Step 6 is dedicated to confounding. The application reminds the user that covariates should be selected "
        "from clinical knowledge and causal reasoning, and not from p values.",
        "It requires every available variable to be classified, either as an adjustment covariate or as not "
        "used. Here, nine variables are declared as adjustment covariates and four are not used.",
        "From this classification, TTF draws a directed acyclic graph. The response at three months is a "
        "post-treatment variable, and it is therefore excluded from the adjustment.",
        "The diagram represents assumptions declared by the research team, not relationships estimated from the "
        "data.",
    ],
    "ps": [
        "Step 7 estimates the propensity score with logistic regression. Coefficients are shown for "
        "transparency, and p values are not used to decide which covariates enter the model.",
        "The C statistic is 0.68. Mirrored histograms and kernel densities show the overlap of the score "
        "between strategies, which is relevant for the positivity assumption.",
    ],
    "weighting": [
        "In Step 8, the user selects the estimand and the weighting method. The primary analysis estimates the "
        "average treatment effect with stabilized inverse probability of treatment weights. Matching and "
        "overlap weighting are also available.",
        "The live code switch, at the top, shows the equivalent code in R, Stata or Python for the current "
        "step, here the stabilized weights, and regenerates it whenever the configuration changes.",
        "Truncation and trimming are never applied silently. Each one requires an explicit decision, which is "
        "recorded in the report.",
    ],
    "diagnostics": [
        "Step 9 summarizes the validation of the analysis. There are no critical problems and one warning, "
        "which concerns positivity: sixteen participants fall outside the region of common support.",
        "The application also warns that statistical balance does not demonstrate that the adjustment set is "
        "causally correct.",
        "Covariate balance is assessed with standardized mean differences, without hypothesis tests. In the "
        "Love plot, the largest absolute difference decreases from 0.40 before weighting to 0.03 after "
        "weighting.",
    ],
    "survival": [
        "Step 10 presents the outcome analysis. The weighted Cox model, with robust variance, yields a hazard "
        "ratio of 0.64, with a 95% confidence interval from 0.54 to 0.75. At 24 months, the difference in "
        "restricted mean survival time is 3.0 months, with a 95% confidence interval from 1.7 to 4.3.",
        "Unweighted and weighted Kaplan-Meier curves are shown below, with the number of participants at risk.",
        "Scaled Schoenfeld residuals and a log minus log plot are provided to examine proportional hazards. "
        "With weights the test is approximate, and the interface says so.",
        "Because these data are simulated, the estimates only illustrate the output and have no clinical "
        "interpretation.",
    ],
    "sensitivity": [
        "Step 11 repeats the whole adjustment process under alternative decisions: an unadjusted "
        "analysis, overlap weighting, weight truncation, a 36-month horizon, stratification by center, and an "
        "exploratory subgroup analysis by sex.",
        "The hazard ratios range from 0.55 in the unadjusted analysis to 0.69 among female participants, against "
        "0.64 in the primary analysis. Subgroup analyses are exploratory, and no correction for multiple "
        "comparisons is applied.",
    ],
    "multiverse": [
        "Step 11b is an optional multiverse analysis. It varies several defensible decisions jointly and "
        "displays every specification in a specification curve. Here, we vary the weighting method and the "
        "truncation, which gives 24 specifications.",
        "The median hazard ratio is 0.63, and every confidence interval lies below one. The multiverse "
        "describes how much the result depends on analytic decisions; it is not a hypothesis test, and it is "
        "not used to select a preferred specification.",
    ],
    "cea": [
        "Step 12 is an optional cost-effectiveness analysis. It reuses the population, the strategies and the "
        "weights of the emulation, so that costs and effects are estimated in the same target population.",
        "Effectiveness is expressed in clinical outcomes, here life years derived from the restricted mean "
        "survival time, and the hazard ratio is not used as incremental effectiveness. Costs come from a "
        "linked file with patient-level resource use.",
        "The unit costs in this demonstration are synthetic, and the software states this in the results. The "
        "base case reports the incremental cost, the incremental effectiveness and the incremental "
        "cost-effectiveness ratio, together with a probabilistic sensitivity analysis, the cost-effectiveness "
        "plane and the acceptability curve.",
    ],
    "report": [
        "In Step 13, the researcher completes the report title and runs the final analysis.",
        "When the analysis finishes, TTF offers the automated report, the configuration, the results, the "
        "analytic data set, and reproducible scripts in Python, R and Stata.",
    ],
    "report_html": [
        "The report documents the specification of the target trial, the methods and the results, followed by "
        "a cautious interpretation.",
        "Because the economic module was enabled, it also includes the cost-effectiveness chapter, and it ends "
        "with the TARGET reporting checklist and the CHEERS 2022 checklist, together with the references and a "
        "reproducibility appendix.",
    ],
    "end": [
        "TTF is released under the MIT license. The source code, documentation and demonstration data are "
        "available at github dot com slash c g t 1 9 8 9 slash TTF.",
        "The demonstration data are simulated and must not be interpreted clinically.",
    ],
}

# Subtitle text differs from the spoken text only where pronunciation needs help.
SUBTITLE_OVERRIDES = {
    "github dot com slash c g t 1 9 8 9 slash TTF": "github.com/cgt1989/TTF",
}

# Respellings applied to the text sent to the speech engine (never to the subtitles).
PRONUNCIATION = [
    ("EGFR", "E G F R"),
    ("ECOG", "E C O G"),
    ("TTF", "T T F"),
    ("SHA-256", "S H A 256"),
    ("p values", "P values"),
    ("C statistic", "C statistic"),
    ("MIT", "M I T"),
    ("CHEERS", "cheers"),
    ("TARGET", "target"),
    ("Kaplan-Meier", "Kaplan Meier"),
    ("Schoenfeld", "Shoenfeld"),
    ("afatinib", "ah fat in ib"),
    ("R and Stata", "R and Stata"),
]
