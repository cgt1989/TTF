"""Code equivalent to each step of the interface (live code panel).

The code is cut from the reproducible R and Stata scripts, so the panel shows exactly what the exported scripts run, and
from the configuration blocks read by the Python engine.
"""

from __future__ import annotations

import pprint
import re

from ttf.config import StudyConfig
from ttf.export.scripts import R_HELPERS, python_script, r_script, stata_script

#: Script sections (numbers of the "---- N." markers; 0 is the preamble that loads the data) shown for each step.
R_SECTIONS = {"data": [0], "population": [1], "time_zero": [3], "treatment": [2], "outcome": [3], "covariates": [4],
              "propensity_score": [4], "weighting": [5], "diagnostics": [6], "survival": [7, 8]}
STATA_SECTIONS = {"data": [0], "population": [1], "time_zero": [3], "treatment": [2], "outcome": [3], "covariates": [4],
                  "propensity_score": [4], "weighting": [5], "diagnostics": [5], "survival": [6]}
#: Configuration blocks of the Python engine for each step.
PY_BLOCKS = {"data": ["data"], "population": ["population"], "time_zero": ["time_zero", "censoring"], "treatment": ["treatment"],
             "outcome": ["outcome", "horizon"], "covariates": ["covariates"], "propensity_score": ["propensity_score"],
             "weighting": ["weighting"], "diagnostics": ["thresholds"], "survival": ["survival", "horizon", "center"],
             "sensitivity": ["sensitivity"], "multiverse": ["multiverse"], "economics": ["economics"], "report": ["report"]}
LANGUAGES = {"r": "R", "stata": "Stata", "python": "Python"}


def sections(script: str, marker: str) -> dict[int, str]:
    """Split a script at its numbered section markers ("# ---- 4." in R, "* ---- 4." in Stata)."""
    pat = re.compile(r"^" + re.escape(marker) + r" ---- (\d+)\.", re.MULTILINE)
    out: dict[int, str] = {}
    hits = list(pat.finditer(script))
    out[0] = script[: hits[0].start()] if hits else script
    for h, nxt in zip(hits, hits[1:] + [None]):
        n = int(h.group(1))
        out[n] = out.get(n, "") + script[h.start(): nxt.start() if nxt else len(script)]
    return {k: v.strip("\n") + "\n" for k, v in out.items()}


def full_script(cfg: StudyConfig, language: str = "r") -> str:
    return {"r": r_script, "stata": stata_script, "python": python_script}[language](cfg)


def step_code(cfg: StudyConfig, step: str, language: str = "r") -> str:
    """Code of ``language`` that performs ``step`` with the current configuration."""
    if language == "python":
        keys = PY_BLOCKS.get(step)
        if not keys:
            return python_script(cfg)
        d = cfg.to_dict()
        body = "\n".join(f"CONFIG[{k!r}] = " + pprint.pformat(d.get(k), indent=1, width=110, sort_dicts=False) for k in keys)
        if step == "economics":
            return ("# TTF engine: cost-effectiveness analysis after the target trial emulation\n"
                    "from ttf.config import StudyConfig\nfrom ttf.data.io import load_data\nfrom ttf.pipeline import run_core\n"
                    "from ttf.economics.uncertainty import run_cea\nfrom ttf.economics.report import build_cea_report\n\n"
                    f"df, meta = load_data({cfg.data.filename!r})\n"
                    + (f"costs, _ = load_data({cfg.economics.cost_data.linked_filename!r})\n" if cfg.economics.cost_data.linked_filename
                       else "costs = None\n") + body +
                    "\n\ncfg = StudyConfig.from_dict(CONFIG)\ncore = run_core(df, cfg)            # clinical analysis (unchanged)\n"
                    "cea = run_cea(core, cfg, costs)         # base case, sensitivity, PSA, scenarios\n"
                    "print(cea.economic_results)\nopen('ttf_cea_report.html', 'w', encoding='utf-8').write(build_cea_report(cea))\n")
        return ("# TTF engine: configuration blocks of this step (they are part of the complete script)\n"
                "from ttf.config import StudyConfig\nfrom ttf.data.io import load_data\nfrom ttf.pipeline import run_analysis\n\n"
                f"df, meta = load_data({cfg.data.filename!r})\n" + body +
                "\n\nresult = run_analysis(df, StudyConfig.from_dict(CONFIG))\n")
    if step == "economics":
        return (("# " if language == "r" else "* ") + "The cost-effectiveness analysis runs in the TTF engine (Python); select Python to see "
                "its code.\n" + ("# " if language == "r" else "* ") + "The complete Python script reproduces both the clinical and the "
                "economic analyses.\n")
    if language == "r":
        secs, marker, cmt = sections(r_script(cfg), "#"), R_SECTIONS, "#"
    else:
        secs, marker, cmt = sections(stata_script(cfg), "*"), STATA_SECTIONS, "*"
    wanted = marker.get(step)
    if not wanted:
        return full_script(cfg, language)
    parts = [secs[n] for n in wanted if n in secs]
    if not parts:
        return f"{cmt} This step does not generate code with the current configuration.\n"
    code = "\n".join(parts)
    if language == "r" and 0 in wanted:
        code = code.replace(R_HELPERS, "\n# ---- helpers: ttf_date(), ttf_days(), ttf_level() ... (see the complete script)\n")
    return code
