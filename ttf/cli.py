"""Command line interface: run a saved configuration on a data file without the graphical interface.

    ttf-run config.json data.csv --out results/ [--lang es] [--bootstrap]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from ttf.audit import AnalysisBlockedError
from ttf.config import StudyConfig
from ttf.data.io import load_data
from ttf.export.scripts import python_script, r_script, stata_script
from ttf.pipeline import run_analysis
from ttf.reporting.report import build_report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ttf-run", description="Target Trial Facilitator (TTF): run a configured analysis")
    p.add_argument("config", help="configuration JSON exported by TTF")
    p.add_argument("data", help="data file (CSV or XLSX)")
    p.add_argument("--out", default="ttf_output", help="output directory")
    p.add_argument("--lang", choices=["es", "en"], default=None, help="report language")
    p.add_argument("--bootstrap", action="store_true", help="add bootstrap confidence intervals")
    p.add_argument("--allow-data-change", action="store_true", help="do not stop when the data fingerprint differs")
    a = p.parse_args(argv)
    with open(a.config, encoding="utf-8") as fh:
        cfg = StudyConfig.from_json(fh.read())
    df, meta = load_data(a.data, sheet=cfg.data.sheet)
    if cfg.data.sha256 and meta["sha256"] != cfg.data.sha256 and not a.allow_data_change:
        print("The data file differs from the one recorded in the configuration (SHA-256 mismatch).", file=sys.stderr)
        return 2
    cfg.data.sha256 = meta["sha256"]
    try:
        res = run_analysis(df, cfg.stamp(), run_bootstrap=a.bootstrap or None)
    except AnalysisBlockedError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    os.makedirs(a.out, exist_ok=True)
    data_name = os.path.basename(a.data)
    files = {
        "ttf_report.html": build_report(res, a.lang),
        "ttf_results.json": json.dumps(res.to_dict(), indent=2, default=str, ensure_ascii=False),
        "ttf_config.json": res.config.to_json(),
        "ttf_analysis.py": python_script(res.config, data_name),
        "ttf_analysis.R": r_script(res.config, data_name),
        "ttf_analysis.do": stata_script(res.config, data_name),
    }
    for name, content in files.items():
        with open(os.path.join(a.out, name), "w", encoding="utf-8") as fh:
            fh.write(content)
    data = res.adjustment.data if res.adjustment is not None else res.cohort.data
    data.to_csv(os.path.join(a.out, "ttf_analysis_dataset.csv"), index=False)
    res.log.to_frame().to_csv(os.path.join(a.out, "ttf_processing_log.csv"), index=False)
    print(json.dumps(res.dashboard(), indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
