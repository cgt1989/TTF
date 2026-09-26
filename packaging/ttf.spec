# PyInstaller specification for the Target Trial Facilitator (TTF) executable.
# Build from the repository root:   pyinstaller packaging/ttf.spec --noconfirm
# On Windows the result is dist/TTF.exe (single file, TTF icon).
import os
import sys

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
sys.path.insert(0, ROOT)
from ttf.version import __version__  # noqa: E402

datas = [
    (os.path.join(ROOT, "app", "streamlit_app.py"), "app"),
    (os.path.join(ROOT, "ttf", "assets"), os.path.join("ttf", "assets")),
]
binaries = []
hiddenimports = collect_submodules("ttf") + ["tkinter", "tkinter.font"]
# The interface script is executed by Streamlit at run time, so its imports are declared explicitly.
for pkg in ("streamlit", "statsmodels", "scipy", "matplotlib", "pandas", "numpy", "jinja2", "markupsafe", "openpyxl"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
for pkg in ("streamlit", "pandas", "numpy", "scipy", "statsmodels", "matplotlib", "jinja2", "openpyxl", "altair", "pyarrow"):
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass

a = Analysis(
    [os.path.join(ROOT, "packaging", "ttf_launcher.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["cryptography", "PyQt5", "PyQt6", "PySide2", "PySide6", "IPython", "jupyter", "notebook", "pytest", "playwright"],
    noarchive=False,
)
pyz = PYZ(a.pure)

# Loading image shown while the single-file executable unpacks (closed by the launcher).
splash = Splash(
    os.path.join(ROOT, "ttf", "assets", "ttf_splash.png"),
    binaries=a.binaries,
    datas=a.datas,
    text_pos=None,
    minify_script=True,
    always_on_top=False,
)

icon = os.path.join(ROOT, "ttf", "assets", "ttf_icon.ico")
version_file = os.path.join(ROOT, "packaging", "version_info.txt")

exe = EXE(
    pyz,
    a.scripts,
    splash,
    splash.binaries,
    a.binaries,
    a.datas,
    [],
    name="TTF",
    icon=icon,
    version=version_file if (sys.platform == "win32" and os.path.exists(version_file)) else None,
    console=True,  # the console window shows the local address and closing it stops the application
    upx=False,
    runtime_tmpdir=None,
)
