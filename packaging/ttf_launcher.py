"""Desktop launcher of Target Trial Facilitator (TTF).

Starts the TTF interface on a local Streamlit server (only reachable from this
computer) and opens it in the default web browser. Closing this window stops
the application. Data never leave the computer.

This file is the entry point of the Windows executable built with PyInstaller
(see packaging/ttf.spec); it can also be run directly with Python.
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser

APP_TITLE = "Target Trial Facilitator (TTF)"


def resource_path(relative: str) -> str:
    """Absolute path to a bundled resource (PyInstaller) or to the source tree."""
    base = getattr(sys, "_MEIPASS", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    return os.path.join(base, relative)


def free_port(start: int = 8501, attempts: int = 50) -> int:
    for port in range(start, start + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("No free local port found between %d and %d." % (start, start + attempts - 1))


def open_when_ready(url: str, timeout: float = 180.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/_stcore/health", timeout=2) as r:
                if r.status == 200:
                    print(f"\n{APP_TITLE} is running at {url}\nClose this window to stop the application.\n", flush=True)
                    if os.environ.get("TTF_NO_BROWSER") != "1":
                        webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.5)
    print("The interface did not start within the expected time.", flush=True)


def selftest() -> int:
    """Run the demonstration analysis without the interface (used to verify a build)."""
    import tempfile

    from ttf import VERSION_LABEL
    from ttf.data.io import load_data
    from ttf.data.profiling import date_formats
    from ttf.demo import demo_config, simulate_nsclc
    from ttf.export.scripts import python_script, r_script, stata_script
    from ttf.pipeline import run_analysis
    from ttf.reporting.report import build_report

    with open(resource_path(os.path.join("app", "streamlit_app.py")), encoding="utf-8") as fh:
        compile(fh.read(), "streamlit_app.py", "exec")
    import streamlit  # noqa: F401  (the interface runtime must be bundled)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "demo_nsclc.csv")
        simulate_nsclc().to_csv(path, index=False)
        df, meta = load_data(path)
        cfg = demo_config()
        cfg.data.sha256 = meta["sha256"]
        cfg.data.date_formats = date_formats(df)
        res = run_analysis(df, cfg)
        html = build_report(res, "es")
        for f in (python_script, r_script, stata_script):
            f(cfg)
    hr = res.survival.hr()
    ok = res.dashboard()["cohort"]["n_total"] == 915 and 0.5 < hr["HR"] < 0.8 and len(html) > 100000
    print(f"TTF {VERSION_LABEL} self-test: N = {res.dashboard()['cohort']['n_total']}, HR = {hr['HR']:.3f} "
          f"({hr['lower']:.3f} to {hr['upper']:.3f}), report {len(html) // 1024} KB: {'PASSED' if ok else 'FAILED'}", flush=True)
    return 0 if ok else 1


def close_splash() -> None:
    """Close the PyInstaller loading image, if the executable shows one."""
    try:
        import pyi_splash  # available only inside the executable

        pyi_splash.close()
    except Exception:
        pass


def warm_up() -> None:
    """Load the scientific libraries in the background while the welcome window is open."""
    try:
        import streamlit.web.cli  # noqa: F401
        import ttf.pipeline  # noqa: F401
        import ttf.reporting.report  # noqa: F401
    except Exception:
        pass


def welcome() -> None:
    """Native welcome window (skipped with --no-welcome, TTF_NO_WELCOME=1 or 'No volver a mostrar')."""
    if "--no-welcome" in sys.argv[1:] or os.environ.get("TTF_NO_WELCOME") == "1":
        return
    from ttf import settings

    if not settings.show_welcome():
        return
    from ttf.welcome_tk import show_welcome

    threading.Thread(target=warm_up, daemon=True).start()
    if show_welcome():
        # the web interface must not show the same window a second time
        os.environ["TTF_WELCOME_SHOWN"] = "1"


def main() -> None:
    close_splash()
    if "--selftest" in sys.argv[1:]:
        sys.exit(selftest())
    welcome()
    port = int(os.environ.get("TTF_PORT") or free_port())
    url = f"http://localhost:{port}"
    app = resource_path(os.path.join("app", "streamlit_app.py"))
    print(f"Starting {APP_TITLE}...", flush=True)
    threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    from streamlit.web import cli as stcli

    sys.argv = [
        "streamlit", "run", app,
        "--global.developmentMode=false",
        f"--server.port={port}",
        "--server.address=127.0.0.1",
        "--server.headless=true",
        "--server.fileWatcherType=none",
        "--server.maxUploadSize=500",
        "--browser.gatherUsageStats=false",
        "--client.toolbarMode=minimal",
        "--theme.base=light",
        "--theme.primaryColor=#2a78d6",
        "--theme.backgroundColor=#ffffff",
        "--theme.secondaryBackgroundColor=#f5f4f1",
        "--theme.textColor=#0b0b0b",
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
