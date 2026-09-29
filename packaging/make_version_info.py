"""Write the Windows version resource (file properties of TTF.exe) from ttf/version.py."""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from ttf.version import APP_NAME, RELEASE_NAME, __version__  # noqa: E402

parts = [int(p) for p in __version__.split(".")[:3]] + [0]
nums = ", ".join(str(p) for p in parts)
TEMPLATE = f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers=({nums}), prodvers=({nums}), mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('040904B0', [
      StringStruct('CompanyName', 'TTF project'),
      StringStruct('FileDescription', '{APP_NAME} (TTF)'),
      StringStruct('FileVersion', '{__version__}'),
      StringStruct('InternalName', 'TTF'),
      StringStruct('LegalCopyright', 'Copyright (c) 2026 C. Gonzalez-Torres, E. Madrid, J.-G. Minonzio, L. Munoz. MIT License'),
      StringStruct('OriginalFilename', 'TTF.exe'),
      StringStruct('ProductName', '{APP_NAME}'),
      StringStruct('ProductVersion', '{__version__} ({RELEASE_NAME})')])]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"""

with open(os.path.join(os.path.dirname(__file__), "version_info.txt"), "w", encoding="utf-8") as fh:
    fh.write(TEMPLATE)
print("version_info.txt written for", __version__)
