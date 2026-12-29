<p align="center"><img src="ttf/assets/ttf_icon.svg" width="120" alt="Target Trial Facilitator (TTF) icon"></p>

# Target Trial Facilitator (TTF)

[Español](README.es.md) | **English** | [Project website](https://cgt1989.github.io/TTF/)

[![Version](https://img.shields.io/badge/version-v2.0.0-2a78d6)](https://github.com/cgt1989/TTF/releases)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25771105.svg)](https://doi.org/10.5281/zenodo.25771105)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests and Windows executable](https://github.com/cgt1989/TTF/actions/workflows/build.yml/badge.svg)](https://github.com/cgt1989/TTF/actions/workflows/build.yml)
[![Python 3.10 or higher](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Interface: Streamlit](https://img.shields.io/badge/interface-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Interface languages: Spanish and English](https://img.shields.io/badge/languages-espa%C3%B1ol%20%7C%20English-orange)](#language)
[![Platforms: Windows and Linux](https://img.shields.io/badge/platforms-Windows%20%7C%20Linux-lightgrey)](#installation-and-use)
[![Exported scripts: Python, R and Stata](https://img.shields.io/badge/scripts-Python%20%7C%20R%20%7C%20Stata-informational)](#workflow)

Web application for the reproducible analysis of observational studies by means of target trial emulation (TTE). TTF guides the investigator from the import of the data set to a complete methodological report, records every analytic decision, and exports scripts that reproduce the analysis in Python, R and Stata.

Version v2.0.0 (October Release) implements the design described by the TARGET guideline (Cashin et al., JAMA 2025): emulation of a pragmatic parallel-group trial with individual assignment and adjustment for baseline confounders.

## Installation and use

```bash
pip install -r requirements.txt
pip install -e .
streamlit run app/streamlit_app.py          # wizard-style interface
```

Platforms: `TTF.exe` for Windows (see below) and `streamlit run` on Linux, where the automated tests run on every change. A macOS version is planned.

The application opens at step 0, *How to prepare your data*, which explains in plain language the rationale of target trial emulation and how to organize the data set (one row per participant, treatment 1/0, outcome 1/0 with its dates or a time in a single unit, and covariates measured at time zero or before), with a downloadable CSV template.

<p align="center"><img src="docs/screenshots/en/guide.png" width="720" alt="Step 0: how to prepare your data"></p>

In the interface, the *Load simulated demonstration data* button loads a simulated cohort of EGFR-positive lung cancer (afatinib versus chemotherapy) with a complete configuration.

### Welcome window

Whenever TTF is opened, a welcome window shows the authors and the capabilities of the application: a native window when `TTF.exe` is started and a dialog in the web interface when `streamlit run` is used. The *Do not show again* checkbox stores the preference in the user profile (`%APPDATA%\TTF\settings.json` on Windows, `~/.config/ttf/settings.json` on other systems), and the *About TTF* button in the sidebar opens the window again.

<p align="center"><img src="docs/screenshots/en/welcome_exe.png" width="620" alt="TTF welcome window"></p>

### Language

The interface is available in Spanish and English. The selector in the upper right corner changes the language of labels, validation messages, tables and figures without losing the analysis configuration; the choice is saved in the same preferences file and also applies to the welcome windows. The report language is chosen separately in step 13 and, by default, matches that of the interface.

<p align="center"><img src="docs/screenshots/en/language.png" width="300" alt="Language selector"></p>

### Windows executable

`TTF.exe` is a single executable with the TTF icon that does not require installing Python. When it is opened, a local server starts (reachable only from the same computer, at `127.0.0.1`) and the interface opens in the default browser; closing the console window stops the application. The data never leave the computer.

* Download: [Releases](https://github.com/cgt1989/TTF/releases) section of the repository, file `TTF-<version>-windows-x64.exe`. Each `v*` tag produces the corresponding release; intermediate builds are kept as the `TTF-windows-x64` artifact in the *Actions* tab.
* While the executable is being unpacked, a loading screen is shown, followed by the welcome window.
* The first start can take between 20 and 60 seconds because the executable unpacks its components.
* The executable is not digitally signed, so Windows SmartScreen may display a warning (*More info* > *Run anyway*).
* `TTF.exe --selftest` runs the demonstration analysis without an interface and verifies the installation; `TTF.exe --no-welcome` skips the welcome window.

Local build on Windows:

```bash
pip install -r requirements.txt pyinstaller
pip install -e .
python packaging/make_version_info.py
pyinstaller packaging/ttf.spec --noconfirm      # result: dist/TTF.exe
```

Headless run from a saved configuration:

```bash
ttf-run examples/demo_config.json examples/demo_nsclc.csv --out results --lang en
```

This generates the HTML report, the results in JSON, the analytic data set with the derived variables, the processing log, and the scripts `ttf_analysis.py`, `ttf_analysis.R` and `ttf_analysis.do`.

Automated tests:

```bash
python -m pytest
```

Screenshots of the interface with the demonstration data: [docs/screenshots](docs/screenshots) (Spanish) and [docs/screenshots/en](docs/screenshots/en) (English). An example report generated automatically is available in [examples/demo_report_es.html](examples/demo_report_es.html) (in Spanish; the same command with `--lang en` produces it in English), and the exported scripts are in [examples/](examples).

<p align="center"><img src="docs/screenshots/en/survival.png" width="720" alt="Step 10: survival analysis"></p>

## Workflow

| Step | Module | Content |
|---|---|---|
| 0 | How to prepare your data | Guide before loading: file format, coding of treatment (1/0), outcome and time, baseline covariates, downloadable template and checklist |
| 1 | Data | Import (CSV, XLSX), variable profile, correctable type inference, identifiers, constant variables and missing data |
| 2 | Population | Sequential inclusion and exclusion criteria, real-time N and flow diagram |
| 3 | Time zero | Definition of the start of follow-up and detection of immortal time relative to treatment initiation |
| 4 | Treatment | Variable, treatment and comparator categories, group sizes and imbalance |
| 5 | Outcome | Time to event (from dates or a precomputed variable), binary or continuous; censoring, time horizon and censoring mechanism table |
| 6 | Baseline covariates | Mandatory classification of all available variables (adjust or not used, with optional justification), DAG built from the classification, confirmation of baseline measurement, and temporal and conceptual warnings |
| 7 | Propensity score | Logistic regression with coefficients, OR, 95% CI, distribution and overlap of the PS (p values are not used to select covariates) |
| 8 | Weighting | Estimand (ATE, ATT, ATO), IPTW, stabilized IPTW, overlap weighting, ATT weights and propensity score matching (PSM); explicit truncation and trimming |
| 9 | Diagnostics | Validation of the analysis (15 checks), SMD before and after, Love plot, PS overlap before and after adjustment, positivity and weights |
| 10 | Survival analysis | Unweighted and weighted Kaplan-Meier, subgroup curves, weighted Cox model with robust variance, Schoenfeld residuals, RMST and optional bootstrap |
| 11 | Sensitivity analysis | Alternative methods, truncation, trimming, PS specification, horizons, exploratory subgroups and analysis by center |
| 11b | Multiverse (optional) | Multiverse of target trials: joint variation of methodological decisions and specification curve |
| 12 | Cost-effectiveness (optional) | Cost-effectiveness analysis with clinical outcomes based on the results of the emulation: perspective, horizon, currency, discounting, costs per patient, effectiveness, ICER, net monetary benefit, one-way, two-way, probabilistic and scenario sensitivity analyses, and a report with the CHEERS 2022 checklist |
| 13 | Report | Final analysis, automated report (Spanish or English) with the option to save it as PDF, high-quality figures, TARGET checklist, configuration, results and scripts |

The sidebar shows the status of each stage (✓ completed, ⚠ warning, ✕ error, ○ pending). Stages can be reviewed in any order without losing the configuration.

## Cost-effectiveness analysis (version 1.0.1)

Step 12, which is optional, allows a cost-effectiveness analysis (CEA) after the emulation, following the sequence *target trial emulation → clinical effectiveness → costs → incremental effectiveness → ICER → uncertainty*. The module is restricted to cost-effectiveness: effectiveness is expressed with observable clinical outcomes (overall survival, life years, restricted mean survival time, progression-free survival, progression-free years, deaths, progressions, hospitalizations or adverse events avoided, or a numeric variable of the user) and quality-adjusted life years, utilities, cost-utility or cost-benefit analysis, budget impact, and Markov, partitioned survival or microsimulation models are not implemented.

* **Integration with the emulation.** The module reuses intervention, comparator, identifier, follow-up, outcome, events, weights of the main analysis and center; it displays this information in read-only mode and does not request it again. Costs and effects are estimated in the same target population as the clinical analysis, which is not modified.
* **Wizard in 11 sections**, each with a *What is this?* panel: perspective (health system, provider, payer, societal or patient, which determines the admitted cost categories), time horizon (1, 3, 5 or 10 years, lifetime or custom), currency and price year with exchange rates and inflation adjustment, discount rates (never assumed), cost data, effectiveness measure, effectiveness estimation, base case, sensitivity analysis, probabilistic analysis, results and report.
* **Costs.** Resource use or costs per patient from the main data set or from a file linked by the identifier, unit costs multiplied by quantities, fixed amounts per patient, and costs per unit of time alive, progression-free or after progression. Each parameter records value, unit, currency, price year, source, publication, author, year, DOI, URL, country and notes. Missing economic data are not imputed: the analysis stops with the message *Missing cost parameter* or *Missing effectiveness parameter*.
* **Effectiveness.** The hazard ratio is not used as incremental effectiveness; survival is transformed into restricted mean survival time or life years. If the horizon exceeds the follow-up, six parametric models are fitted (exponential, Weibull, Gompertz, log-normal, log-logistic and generalized gamma) with AIC, BIC and a visual comparison of the observed and extrapolated periods; TTF never selects the model.
* **Results.** Incremental cost and effectiveness, ICER with its unit generated automatically (for example, CLP per life year gained), description of dominance without recommending strategies, net monetary benefit for the thresholds entered by the user, cost-effectiveness plane with labeled quadrants, acceptability curve, and a *How was this calculated?* button that shows the formula, inputs, data source and assumptions of each result.
* **Uncertainty.** Sampling uncertainty (individual contributions of costs and effects of the same patients), parameter uncertainty (gamma, beta, normal or log-normal distributions; 1,000 to 50,000 simulations with a seed) and structural uncertainty (model, horizon and cost structure scenarios) are kept separate, in addition to one-way analyses with a tornado diagram and two-way analyses.
* **Report and reproducibility.** A 20-section report with the CHEERS 2022 checklist, an exportable specification in JSON and a Python script that reproduces the emulation and the economic evaluation. The cost-effectiveness chapter is also incorporated into the main report.

<p align="center"><img src="docs/screenshots/en/cea_base.png" width="720" alt="Step 12: base case of the cost-effectiveness analysis"></p>

The example [examples/demo_report_cea_es.html](examples/demo_report_cea_es.html) (in Spanish) uses the simulated cohort and a synthetic resource-use file ([examples/demo_nsclc_resources.csv](examples/demo_nsclc_resources.csv), configuration in `examples/demo_config_cea.json`). The unit costs are synthetic demonstration values, not real prices, and all results state so. From the command line:

```bash
ttf-run examples/demo_config_cea.json examples/demo_nsclc.csv --costs examples/demo_nsclc_resources.csv --out results --lang en
```

## What's new in version 1.0.0

### Causal selection of covariates and DAG

Step 6 is no longer limited to choosing covariates. A box reminds the user that selection must rest on clinical knowledge and causal reasoning, and not on statistical associations or p values. The application then shows the treatment and the outcome, which are excluded from the propensity score, and requires **all** available variables to be classified as *Adjust (propensity score)* or *Do not use in the adjustment*. If a data set has 30 variables, 1 for treatment, 1 for the outcome and 8 chosen for adjustment, TTF identifies the remaining 20 as unclassified and does not allow the user to continue until they are classified (a button marks them in bulk as *Do not use in the adjustment*). Each decision admits an optional justification that does not block the analysis: not a confounder according to the DAG, causal mediator, collider, post-treatment variable, instrumental variable, redundant or represented by another variable, insufficient information to establish its causal relationship, not a baseline variable, or another reason in free text.

With each change, a directed acyclic graph (DAG) is redrawn: the adjustment covariates appear as common causes of the treatment (I) and the outcome (O); instruments (Z), mediators (M), colliders (C) and post-treatment variables (P) are placed in red at their causal position, and the remaining unused variables in gray. The diagram represents the assumptions declared by the research team and not relationships estimated from the data. It is incorporated into the report, together with the classification table and its justifications, as a reproducible record of the adjustment decisions, and the R and Stata scripts document it in comments.

<p align="center"><img src="docs/screenshots/en/covariates.png" width="720" alt="Step 6: causal classification of the variables and DAG"></p>

In step 9, a second box warns that good statistical balance does not demonstrate that the adjustment set is causally correct.

### Live code panel

The *Live code* switch, next to the language selector, divides the interface into three zones: the steps on the left, the analysis in the center and, on the right, the R, Stata or Python code equivalent to the current step (reading the CSV, eligibility criteria, time zero, propensity score, weights, balance, Kaplan-Meier and Cox). The code is regenerated from the configuration with each change and corresponds to the sections of the exported scripts; the complete script can be viewed and downloaded from the same panel.

<p align="center"><img src="docs/screenshots/en/code_panel.png" width="720" alt="Live code panel"></p>

### Figures, PS overlap and subgroup curves

* **Propensity score overlap.** In addition to the mirrored histograms, steps 7 and 9 and the report show the kernel densities of the PS by strategy in the unadjusted and in the adjusted (or matched) sample.
* **Kaplan-Meier by subgroup.** Step 10 allows the curves by strategy to be drawn within the levels of any variable (for example, sex or categorized age). Numeric variables with many values are grouped by cut points defined by the user or by quantiles. This is a descriptive analysis: the adjusted curves use the weights of the main analysis and the propensity score is not re-estimated within each subgroup.
* **High-quality figures.** Step 13 exports the selected figures as PNG, PDF, SVG, TIFF or JPEG, at 150, 300, 600 or 1200 dpi, in a ZIP file.
* **PDF report.** The HTML report includes a *Save as PDF* button that opens the browser print dialog; the button does not appear in the printed document.

<p align="center"><img src="docs/screenshots/en/figure_export.png" width="720" alt="High-quality figure export"></p>

### Upcoming features

The *Upcoming features* button, under *About TTF*, summarizes the planned developments: validation of the application through a complete target trial emulation, compared with a reference analysis defined beforehand by the authors; economic analyses (costs, cost-effectiveness and other methodologies); a native version without dependence on Streamlit; a macOS version; and interoperability with clinical data capture platforms such as REDCap.

## Multicenter data

When the center variable is defined (step 11), TTF offers:

* Description by center (size, proportion in each strategy, events and follow-up) with alerts for small centers, centers with few events, or centers with a single strategy.
* Kaplan-Meier and Nelson-Aalen cumulative hazard curves by center and strategy, unweighted and weighted.
* Hazard ratio by center (weighted Cox model within each center) with forest plot, Cochran's Q, I² and a treatment × center interaction test in a stratified model, identified as exploratory.
* Cox model stratified by center and standard errors clustered by center (with a warning when there are fewer than 30 centers).
* Sensitivity analyses excluding one center at a time or restricted to selected centers.

## Multiverse of target trials (optional)

Step 11b allows defensible methodological decisions to be varied jointly: weighting method, truncation, trimming, optional covariates, optional eligibility criteria, handling of missing data, time horizon and stratification by center. Each combination is analyzed with the complete process and the results are displayed as a specification curve, together with the distribution of the hazard ratios, the proportion of specifications whose interval excludes the null value, the ratio between the variance attributable to the specifications and the sampling variance, and the average change in the log hazard ratio associated with each decision. The multiverse describes the dependence of the result on analytic decisions; it is not a hypothesis test and is not used to choose a specification.

The following figures correspond to the simulated demonstration data (`examples/demo_nsclc.csv`). Seven decisions were varied: weighting method (stabilized IPTW, IPTW, overlap), weight truncation (none, 1st and 99th percentiles), inclusion of `comorbidity_index` and `egfr_mutation`, application of the exclusion criterion for prior systemic treatment, time horizon (60 or 36 months) and stratification of the Cox model by center, which produced 192 specifications.

<p align="center"><img src="docs/figures/en/multiverse_specification_curve.png" width="820" alt="Specification curve of the demonstration multiverse"></p>

In the upper panel, each specification is ordered by its hazard ratio, with its 95% CI; the marker shape indicates the estimand (circle, ATE; square, ATO) and the orange circle marks the primary analysis. The lower panel shows the options that define each specification; in black, the option of the primary analysis. In this example, the 192 hazard ratios ranged from 0.58 to 0.67 (median 0.62), all 95% CIs excluded 1, and the primary analysis (HR 0.64) was at the 71st percentile. The variance of the log HR across specifications was 23% of the average sampling variance.

<p align="center"><img src="docs/figures/en/multiverse_decision_influence.png" width="720" alt="Descriptive influence of each decision"></p>

For each alternative option, the second figure summarizes the average ratio between the hazard ratio obtained and that of the option of the primary analysis, estimated with a descriptive linear model of the log HR on all the decisions. In the demonstration data, excluding `egfr_mutation` from the propensity score was the decision with the greatest influence (ratio 0.93), whereas the weighting method and truncation changed the HR by less than 1%. Both figures, the table of specifications and the summaries are displayed in step 11b and are incorporated into the final report when the multiverse is included in the analysis.

## Propensity score matching

In addition to weighting, step 8 offers propensity score matching (PSM) to estimate the ATT. Each treated participant is matched with up to *k* comparators using the greedy nearest-neighbor algorithm on the logit of the propensity score, with or without replacement and within a caliper expressed in pooled standard deviations of the logit (0.2 by default, according to Austin, 2011). Treated participants are processed in a deterministic order (by default, from highest to lowest propensity score), so the R and Stata scripts reproduce exactly the same matched sample.

The matched sample is represented by weights (1 for matched treated participants, the sum of 1/*k* for each comparator and 0 for unmatched participants). Thus, the balance before adjustment and the crude analysis still use the whole cohort, whereas the adjusted Kaplan-Meier curves, Cox model and RMST are estimated in the matched sample. Without replacement, the robust variance is clustered by matched set; with replacement, the application warns that this variance does not account for the reuse of comparators and recommends the bootstrap, which repeats the matching in each replicate. Treated participants left without a match are also reported, because in that case the estimate refers to the matched treated and not to all treated participants.

<p align="center"><img src="docs/screenshots/en/matching.png" width="720" alt="Step 8: propensity score matching"></p>

The report [examples/demo_report_psm_es.html](examples/demo_report_psm_es.html) (in Spanish) shows a complete analysis with matching (configuration in `examples/demo_config_psm.json`). In the simulated data there are almost two treated participants per comparator, so 1:1 matching without replacement would leave about half of the treated unmatched. The example therefore uses 1:1 matching with replacement, a caliper of 0.2 and bootstrap intervals. A total of 587 of 600 treated participants were matched with 210 distinct comparators, and the maximum SMD decreased from 0.38 to 0.13. The hazard ratio was 0.69 (robust 95% CI 0.55 to 0.87; bootstrap 0.52 to 0.78). The report warns about residual imbalance in five terms and that a single comparator came to represent 19 treated participants.

## Methodological principles incorporated

* PS covariates must be baseline; variables that define the treatment, the outcome or censoring are locked, and those declared to be after time zero prevent the analysis.
* All available variables must be explicitly classified (adjust or not used) before continuing, and the classification is documented as a declared DAG (VanderWeele, 2019; Tennant et al., 2021).
* Balance is assessed with standardized mean differences, with the same denominator before and after adjustment; hypothesis tests are not used.
* Truncation and trimming are never applied silently and are recorded in the report.
* Negative follow-up times block the analysis unless there is an explicit decision to exclude them.
* Critical problems stop the analysis; warnings are displayed and incorporated into the interpretation.
* The report distinguishes estimand and model, and states the causal interpretation conditional on the identification assumptions.

## Numerical validation

The estimators were implemented transparently in `ttf/outcome` and compared with R 4.3.3 and the `survival` package 3.5-8 (`tests/test_survival_reference.py`):

* Weighted Cox model (Efron and Breslow, with and without strata): coefficients, robust and model-based variance, and log-likelihood identical up to 1e-5.
* `cox.zph` (km, rank and identity transformations, with weights and strata): statistics identical up to 1e-4.
* Kaplan-Meier with weights (robust variance) and without weights (Greenwood), log-log CIs and median with its CI.
* Unweighted RMST identical to the `survRM2` formula.
* The exported R script reproduces the HR, its CI, the proportional hazards test and the RMST differences of the application engine (`tests/test_pipeline.py`).
* Propensity score matching (1:1 and 1:k, with and without replacement): the matched sample, the hazard ratio with variance clustered by matched set, the proportional hazards test and the RMST agree with the exported R script and `survival` (`tests/test_matching.py`).
* Nelson-Aalen cumulative hazard (with and without weights), Cox model with errors clustered by center, hazard ratios by center, Cochran's Q, I² and the treatment × center interaction test: identical to R.

The Stata do-file follows the same steps but was not run in the test environment. The multiverse is reproduced with the Python script.

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the description of the methods in [docs/METHODS.md](docs/METHODS.md) (both in Spanish).

```
ttf/
  config.py          structured configuration (JSON): single source of the analytic decisions
  audit.py           validation problems (Critical, Warning, Information) and processing log
  i18n.py            bilingual texts (Spanish and English) of messages, tables and log
  data/              import and variable profile                            (Data processing)
  design/            population, time zero, treatment, outcome, censoring   (Study design)
  adjustment/        propensity score, weights, balance, positivity         (Confounding adjustment)
  outcome/           Kaplan-Meier, Cox, Schoenfeld, RMST, bootstrap         (Outcome analysis)
  sensitivity.py     sensitivity and subgroup analyses                      (Sensitivity analysis)
  validation.py      validation engine                                      (Validation engine)
  pipeline.py        orchestration and structured results
  reporting/         tables, figures, text, TARGET checklist and HTML report (Reporting engine)
  economics/         cost-effectiveness analysis (configuration, costs, effectiveness, extrapolation, uncertainty, report)
  export/            reproducible scripts in Python, R and Stata and code by step (live panel)
app/streamlit_app.py interface (Frontend)
packaging/           desktop launcher and PyInstaller specification (TTF.exe)
```

## Limitations of version v2.0.0 (October Release)

* Planned but not implemented methods: optimal or full matching, IPWRA, AIPW, Super Learner, GBM and random forest for the PS, multiple imputation, SAV and DTA formats.
* Designs with cloning, artificial censoring and weighting (grace periods, sustained strategies) and sequential trials are not implemented; the application warns when the design would require them.
* The robust variance treats the weights as fixed; for the final analysis, the bootstrap that re-estimates the propensity score is recommended.
* The proportional hazards test with inverse probability weights is approximate, so it is accompanied by graphical diagnostics.
* The demonstration data are simulated and must not be interpreted clinically; the unit costs of the demonstration are synthetic.
* The economic analysis is limited to cost-effectiveness with clinical outcomes; observed individual costs are not extrapolated beyond the follow-up, and count outcomes refer to the observed follow-up.

## Authors

Carlos González-Torres, Eva Madrid, Jean-Gabriel Minonzio and Leonel Muñoz (Universidad de Valparaíso).

Comments and suggestions: carlos.gonzalezt@postgrado.uv.cl

## License and citation

TTF is distributed under the MIT license (see [LICENSE](LICENSE)). To cite the software, use the metadata in [CITATION.cff](CITATION.cff) (GitHub's *Cite this repository* button) or the following reference:

> González-Torres C, Madrid E, Minonzio JG, Muñoz L. Target Trial Facilitator (TTF): a guided application for the reproducible analysis of observational data under the target trial emulation framework [software]. Version 2.0.0. Zenodo; 2026. doi:10.5281/zenodo.25771105

This DOI identifies version 2.0.0. To refer to all versions of TTF, use [10.5281/zenodo.25771104](https://doi.org/10.5281/zenodo.25771104).

## Main methodological references

1. Hernán MA, Robins JM. Using big data to emulate a target trial when a randomized trial is not available. Am J Epidemiol. 2016;183(8):758-64. doi:10.1093/aje/kwv254
2. Hernán MA, Sauer BC, Hernández-Díaz S, Platt R, Shrier I. Specifying a target trial prevents immortal time bias and other self-inflicted injuries in observational analyses. J Clin Epidemiol. 2016;79:70-5. doi:10.1016/j.jclinepi.2016.04.014
3. Cashin AG, Hansford HJ, Hernán MA, Swanson SA, Lee H, Jones MD, et al. Transparent reporting of observational studies emulating a target trial: the TARGET statement. JAMA. 2025;334(12):1084-93. doi:10.1001/jama.2025.13350
4. Austin PC, Stuart EA. Moving towards best practice when using inverse probability of treatment weighting (IPTW) using the propensity score to estimate causal treatment effects in observational studies. Stat Med. 2015;34(28):3661-79. doi:10.1002/sim.6607
5. Li F, Morgan KL, Zaslavsky AM. Balancing covariates via propensity score weighting. J Am Stat Assoc. 2018;113(521):390-400. doi:10.1080/01621459.2016.1260466
6. Steegen S, Tuerlinckx F, Gelman A, Vanpaemel W. Increasing transparency through a multiverse analysis. Perspect Psychol Sci. 2016;11(5):702-12. doi:10.1177/1745691616658637
7. Simonsohn U, Simmons JP, Nelson LD. Specification curve analysis. Nat Hum Behav. 2020;4(11):1208-14. doi:10.1038/s41562-020-0912-z
8. Ferguson EL, Zimmerman SC, Jiang C, Choi M, Meyers TJ, Hoffmann TJ, et al. Uncertainty in the estimated effects of statin initiation on risk of dementia: using a multiverse analysis to assess sources of variability. Eur J Epidemiol. 2025;40(4):407-17. doi:10.1007/s10654-025-01231-y
9. Austin PC. Variance estimation when using inverse probability of treatment weighting (IPTW) with survival analysis. Stat Med. 2016;35(30):5642-55. doi:10.1002/sim.7084
10. Royston P, Parmar MKB. Restricted mean survival time: an alternative to the hazard ratio for the design and analysis of randomized trials with a time-to-event outcome. BMC Med Res Methodol. 2013;13:152. doi:10.1186/1471-2288-13-152
11. Austin PC. Optimal caliper widths for propensity-score matching when estimating differences in means and differences in proportions in observational studies. Pharm Stat. 2011;10(2):150-61. doi:10.1002/pst.433
12. Austin PC. The use of propensity score methods with survival or time-to-event outcomes: reporting measures of effect similar to those used in randomized experiments. Stat Med. 2014;33(7):1242-58. doi:10.1002/sim.5984
13. Austin PC, Cafri G. Variance estimation when using propensity-score matching with replacement with survival or time-to-event outcomes. Stat Med. 2020;39(11):1623-40. doi:10.1002/sim.8502
14. VanderWeele TJ. Principles of confounder selection. Eur J Epidemiol. 2019;34(3):211-9. doi:10.1007/s10654-019-00494-6
15. Tennant PWG, Murray EJ, Arnold KF, Berrie L, Fox MP, Gadd SC, et al. Use of directed acyclic graphs (DAGs) to identify confounders in applied health research: review and recommendations. Int J Epidemiol. 2021;50(2):620-32. doi:10.1093/ije/dyaa213
16. Husereau D, Drummond M, Augustovski F, de Bekker-Grob E, Briggs AH, Carswell C, et al. Consolidated Health Economic Evaluation Reporting Standards 2022 (CHEERS 2022) statement: updated reporting guidance for health economic evaluations. BMJ. 2022;376:e067975. doi:10.1136/bmj-2021-067975
17. Ramsey SD, Willke RJ, Glick H, Reed SD, Augustovski F, Jonsson B, et al. Cost-effectiveness analysis alongside clinical trials II-An ISPOR Good Research Practices Task Force report. Value Health. 2015;18(2):161-72. doi:10.1016/j.jval.2015.02.001
18. Kreif N, Grieve R, Sadique MZ. Statistical methods for cost-effectiveness analyses that use observational data: a critical appraisal tool and review of current practice. Health Econ. 2013;22(4):486-500. doi:10.1002/hec.2806
19. Stinnett AA, Mullahy J. Net health benefits: a new framework for the analysis of uncertainty in cost-effectiveness analysis. Med Decis Making. 1998;18(2 Suppl):S68-80. doi:10.1177/0272989X98018002S09
20. Fenwick E, Claxton K, Sculpher M. Representing uncertainty: the role of cost-effectiveness acceptability curves. Health Econ. 2001;10(8):779-87. doi:10.1002/hec.635
21. Briggs AH, Weinstein MC, Fenwick EA, Karnon J, Sculpher MJ, Paltiel AD. Model parameter estimation and uncertainty analysis: a report of the ISPOR-SMDM Modeling Good Research Practices Task Force Working Group-6. Med Decis Making. 2012;32(5):722-32. doi:10.1177/0272989X12458348
22. Latimer NR. Survival analysis for economic evaluations alongside clinical trials--extrapolation with patient-level data: inconsistencies, limitations, and a practical guide. Med Decis Making. 2013;33(6):743-54. doi:10.1177/0272989X12472398
23. Cox C, Chu H, Schneider MF, Muñoz A. Parametric survival analysis and taxonomy of hazard functions for the generalized gamma distribution. Stat Med. 2007;26(23):4352-74. doi:10.1002/sim.2836

The automated report includes the complete list of references cited in each analysis.
