"""Methodological references cited by the automated report (Vancouver style).

Every entry was checked against PubMed or the publisher record before
inclusion. References are cited in the report only where the corresponding
method is actually used.
"""

REFERENCES = {
    "husereau2022": "Husereau D, Drummond M, Augustovski F, de Bekker-Grob E, Briggs AH, Carswell C, et al. Consolidated Health "
                    "Economic Evaluation Reporting Standards 2022 (CHEERS 2022) statement: updated reporting guidance for health "
                    "economic evaluations. BMJ. 2022;376:e067975. doi:10.1136/bmj-2021-067975",
    "ramsey2015": "Ramsey SD, Willke RJ, Glick H, Reed SD, Augustovski F, Jonsson B, et al. Cost-effectiveness analysis alongside "
                  "clinical trials II-An ISPOR Good Research Practices Task Force report. Value Health. 2015;18(2):161-72. "
                  "doi:10.1016/j.jval.2015.02.001",
    "kreif2013": "Kreif N, Grieve R, Sadique MZ. Statistical methods for cost-effectiveness analyses that use observational data: a "
                 "critical appraisal tool and review of current practice. Health Econ. 2013;22(4):486-500. doi:10.1002/hec.2806",
    "stinnett1998": "Stinnett AA, Mullahy J. Net health benefits: a new framework for the analysis of uncertainty in cost-effectiveness "
                    "analysis. Med Decis Making. 1998;18(2 Suppl):S68-80. doi:10.1177/0272989X98018002S09",
    "fenwick2001": "Fenwick E, Claxton K, Sculpher M. Representing uncertainty: the role of cost-effectiveness acceptability curves. "
                   "Health Econ. 2001;10(8):779-87. doi:10.1002/hec.635",
    "briggs2012": "Briggs AH, Weinstein MC, Fenwick EA, Karnon J, Sculpher MJ, Paltiel AD. Model parameter estimation and uncertainty "
                  "analysis: a report of the ISPOR-SMDM Modeling Good Research Practices Task Force Working Group-6. Med Decis Making. "
                  "2012;32(5):722-32. doi:10.1177/0272989X12458348",
    "latimer2013": "Latimer NR. Survival analysis for economic evaluations alongside clinical trials--extrapolation with patient-level "
                   "data: inconsistencies, limitations, and a practical guide. Med Decis Making. 2013;33(6):743-54. "
                   "doi:10.1177/0272989X12472398",
    "cox2007": "Cox C, Chu H, Schneider MF, Muñoz A. Parametric survival analysis and taxonomy of hazard functions for the generalized "
               "gamma distribution. Stat Med. 2007;26(23):4352-74. doi:10.1002/sim.2836",
    "vanderweele2019": "VanderWeele TJ. Principles of confounder selection. Eur J Epidemiol. 2019;34(3):211-9. "
                       "doi:10.1007/s10654-019-00494-6",
    "tennant2021": "Tennant PWG, Murray EJ, Arnold KF, Berrie L, Fox MP, Gadd SC, et al. Use of directed acyclic graphs (DAGs) to "
                   "identify confounders in applied health research: review and recommendations. Int J Epidemiol. "
                   "2021;50(2):620-32. doi:10.1093/ije/dyaa213",
    "hernan2016": "Hernán MA, Robins JM. Using big data to emulate a target trial when a randomized trial is not available. "
                  "Am J Epidemiol. 2016;183(8):758-64. doi:10.1093/aje/kwv254",
    "hernan2016b": "Hernán MA, Sauer BC, Hernández-Díaz S, Platt R, Shrier I. Specifying a target trial prevents immortal time bias "
                   "and other self-inflicted injuries in observational analyses. J Clin Epidemiol. 2016;79:70-5. "
                   "doi:10.1016/j.jclinepi.2016.04.014",
    "target2025": "Cashin AG, Hansford HJ, Hernán MA, Swanson SA, Lee H, Jones MD, et al. Transparent reporting of observational "
                  "studies emulating a target trial: the TARGET statement. JAMA. 2025;334(12):1084-93. doi:10.1001/jama.2025.13350",
    "austin2015": "Austin PC, Stuart EA. Moving towards best practice when using inverse probability of treatment weighting (IPTW) "
                  "using the propensity score to estimate causal treatment effects in observational studies. Stat Med. "
                  "2015;34(28):3661-79. doi:10.1002/sim.6607",
    "cole2008": "Cole SR, Hernán MA. Constructing inverse probability weights for marginal structural models. Am J Epidemiol. "
                "2008;168(6):656-64. doi:10.1093/aje/kwn164",
    "li2018": "Li F, Morgan KL, Zaslavsky AM. Balancing covariates via propensity score weighting. J Am Stat Assoc. "
              "2018;113(521):390-400. doi:10.1080/01621459.2016.1260466",
    "thomas2020": "Thomas LE, Li F, Pencina MJ. Overlap weighting: a propensity score method that mimics attributes of a "
                  "randomized clinical trial. JAMA. 2020;323(23):2417-8. doi:10.1001/jama.2020.7819",
    "austin2009": "Austin PC. Balance diagnostics for comparing the distribution of baseline covariates between treatment groups "
                  "in propensity-score matched samples. Stat Med. 2009;28(25):3083-107. doi:10.1002/sim.3697",
    "xie2005": "Xie J, Liu C. Adjusted Kaplan-Meier estimator and log-rank test with inverse probability of treatment weighting "
               "for survival data. Stat Med. 2005;24(20):3089-110. doi:10.1002/sim.2174",
    "linwei1989": "Lin DY, Wei LJ. The robust inference for the Cox proportional hazards model. J Am Stat Assoc. "
                  "1989;84(408):1074-8. doi:10.1080/01621459.1989.10478874",
    "grambsch1994": "Grambsch PM, Therneau TM. Proportional hazards tests and diagnostics based on weighted residuals. "
                    "Biometrika. 1994;81(3):515-26. doi:10.1093/biomet/81.3.515",
    "royston2013": "Royston P, Parmar MKB. Restricted mean survival time: an alternative to the hazard ratio for the design and "
                   "analysis of randomized trials with a time-to-event outcome. BMC Med Res Methodol. 2013;13:152. "
                   "doi:10.1186/1471-2288-13-152",
    "austin2016": "Austin PC. Variance estimation when using inverse probability of treatment weighting (IPTW) with survival "
                  "analysis. Stat Med. 2016;35(30):5642-55. doi:10.1002/sim.7084",
    "higgins2002": "Higgins JPT, Thompson SG. Quantifying heterogeneity in a meta-analysis. Stat Med. 2002;21(11):1539-58. "
                   "doi:10.1002/sim.1186",
    "steegen2016": "Steegen S, Tuerlinckx F, Gelman A, Vanpaemel W. Increasing transparency through a multiverse analysis. "
                   "Perspect Psychol Sci. 2016;11(5):702-12. doi:10.1177/1745691616658637",
    "simonsohn2020": "Simonsohn U, Simmons JP, Nelson LD. Specification curve analysis. Nat Hum Behav. 2020;4(11):1208-14. "
                     "doi:10.1038/s41562-020-0912-z",
    "ferguson2025": "Ferguson EL, Zimmerman SC, Jiang C, Choi M, Meyers TJ, Hoffmann TJ, et al. Uncertainty in the estimated effects of "
                    "statin initiation on risk of dementia: using a multiverse analysis to assess sources of variability. "
                    "Eur J Epidemiol. 2025;40(4):407-17. doi:10.1007/s10654-025-01231-y",
    "austin2011intro": "Austin PC. An introduction to propensity score methods for reducing the effects of confounding in observational "
                       "studies. Multivariate Behav Res. 2011;46(3):399-424. doi:10.1080/00273171.2011.568786",
    "stuart2010": "Stuart EA. Matching methods for causal inference: a review and a look forward. Stat Sci. 2010;25(1):1-21. "
                  "doi:10.1214/09-STS313",
    "austin2011cal": "Austin PC. Optimal caliper widths for propensity-score matching when estimating differences in means and "
                     "differences in proportions in observational studies. Pharm Stat. 2011;10(2):150-61. doi:10.1002/pst.433",
    "austin2014": "Austin PC. The use of propensity score methods with survival or time-to-event outcomes: reporting measures of effect "
                  "similar to those used in randomized experiments. Stat Med. 2014;33(7):1242-58. doi:10.1002/sim.5984",
    "austin2020": "Austin PC, Cafri G. Variance estimation when using propensity-score matching with replacement with survival or "
                  "time-to-event outcomes. Stat Med. 2020;39(11):1623-40. doi:10.1002/sim.8502",
    "hernan2010": "Hernán MA. The hazards of hazard ratios. Epidemiology. 2010;21(1):13-5. doi:10.1097/EDE.0b013e3181c1ea43",
}


class Citer:
    """Numbers references in order of first citation."""

    def __init__(self) -> None:
        self.order: list[str] = []

    def __call__(self, *keys: str) -> str:
        nums = []
        for k in keys:
            if k not in REFERENCES:
                raise KeyError(k)
            if k not in self.order:
                self.order.append(k)
            nums.append(self.order.index(k) + 1)
        return "[" + ",".join(str(n) for n in sorted(nums)) + "]"

    def bibliography(self) -> list[str]:
        return [f"{i + 1}. {REFERENCES[k]}" for i, k in enumerate(self.order)]
