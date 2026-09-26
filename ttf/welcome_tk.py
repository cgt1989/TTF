"""Native welcome window shown when the desktop application (TTF.exe) starts.

It uses only tkinter so that it appears before the scientific libraries are
loaded. Returns when the user presses 'Entrar' or closes the window.
"""

from __future__ import annotations

import os

from ttf import welcome as W
from ttf import settings


def _font_family(root) -> str:
    from tkinter import font as tkfont

    available = set(tkfont.families(root))
    for f in ("Segoe UI", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"):
        if f in available:
            return f
    return "TkDefaultFont"


def show_welcome(on_close=None) -> bool:
    """Show the window; returns True if it was displayed (False when no display is available)."""
    try:
        import tkinter as tk
    except ImportError:
        return False
    try:
        root = tk.Tk()
    except tk.TclError:
        return False  # no graphical display (for example, a server or continuous integration)
    t = W.texts(settings.language())
    root.title(t["title"])
    root.configure(bg="#ffffff")
    root.resizable(False, False)
    ico = W.asset("ttf_icon.ico")
    try:
        if os.name == "nt" and os.path.exists(ico):
            root.iconbitmap(ico)
        else:
            root.iconphoto(True, tk.PhotoImage(file=W.ICON_96_PNG if os.path.exists(W.ICON_96_PNG) else W.ICON_PNG))
    except tk.TclError:
        pass
    fam = _font_family(root)
    width, height, left_w = 900, 640, 300
    root.geometry(f"{width}x{height}")
    root.update_idletasks()
    x = (root.winfo_screenwidth() - width) // 2
    y = max((root.winfo_screenheight() - height) // 2 - 30, 0)
    root.geometry(f"{width}x{height}+{x}+{y}")

    # ---- left panel ---------------------------------------------------------------
    left = tk.Frame(root, bg=W.NAVY, width=left_w, height=height)
    left.pack(side="left", fill="y")
    left.pack_propagate(False)
    images = []
    icon_path = W.ICON_96_PNG if os.path.exists(W.ICON_96_PNG) else W.ICON_PNG
    icon = tk.PhotoImage(file=icon_path)
    images.append(icon)
    pad = 30
    tk.Label(left, image=icon, bg=W.NAVY, bd=0).pack(anchor="w", padx=pad, pady=(34, 12))
    tk.Label(left, text=W.APP_ACRONYM, bg=W.NAVY, fg=W.NAVY_TEXT, font=(fam, 40, "bold")).pack(anchor="w", padx=pad - 3)
    tk.Label(left, text=W.APP_NAME, bg=W.NAVY, fg="#dbe6f2", font=(fam, 13)).pack(anchor="w", padx=pad)
    tk.Label(left, text=W.VERSION_LABEL, bg=W.NAVY, fg=W.NAVY_MUTED, font=(fam, 11)).pack(anchor="w", padx=pad, pady=(6, 22))
    tk.Label(left, text=t["authors"], bg=W.NAVY, fg=W.NAVY_ACCENT, font=(fam, 10, "bold")).pack(anchor="w", padx=pad, pady=(0, 4))
    for a in W.AUTHORS:
        tk.Label(left, text=a, bg=W.NAVY, fg=W.NAVY_TEXT, font=(fam, 12)).pack(anchor="w", padx=pad)
    tk.Label(left, text=W.INSTITUTION, bg=W.NAVY, fg=W.NAVY_MUTED, font=(fam, 11)).pack(anchor="w", padx=pad, pady=(12, 0))
    tk.Label(left, text=t["code"], bg=W.NAVY, fg=W.NAVY_MUTED, font=(fam, 9), justify="left",
             wraplength=left_w - 2 * pad).pack(side="bottom", anchor="w", padx=pad, pady=(0, 24))

    # ---- right panel --------------------------------------------------------------
    right = tk.Frame(root, bg="#ffffff")
    right.pack(side="left", fill="both", expand=True)
    rp = 30
    tk.Label(right, text=t["headline"], bg="#ffffff", fg=W.TITLE, font=(fam, 17, "bold"), justify="left",
             wraplength=width - left_w - 2 * rp).pack(anchor="w", padx=rp, pady=(30, 10))
    tk.Frame(right, bg=W.RULE, height=1).pack(fill="x", padx=rp)

    bottom = tk.Frame(right, bg="#ffffff")
    bottom.pack(side="bottom", fill="x", padx=rp, pady=(8, 24))
    dont_show = tk.BooleanVar(value=False)
    tk.Checkbutton(bottom, text=t["dont_show"], variable=dont_show, bg="#ffffff", activebackground="#ffffff",
                   font=(fam, 11), bd=0, highlightthickness=0).pack(side="left")

    def enter(*_):
        if dont_show.get():
            settings.save(show_welcome=False)
        root.destroy()

    tk.Button(bottom, text=t["enter"], command=enter, font=(fam, 11), width=14, relief="groove", bg="#ffffff",
              activebackground="#eef3f9", cursor="hand2").pack(side="right")
    if os.path.exists(W.FALP_LOGO_PNG):
        logo = tk.PhotoImage(file=W.FALP_LOGO_PNG)
        images.append(logo)
        tk.Label(right, image=logo, bg="#ffffff", bd=0).pack(side="bottom", anchor="w", padx=rp - 4, pady=(6, 4))

    text = tk.Text(right, bg="#ffffff", fg=W.BODY, bd=0, highlightthickness=0, wrap="word", font=(fam, 11),
                   padx=0, pady=0, cursor="arrow", height=14, spacing1=2, spacing3=10)
    text.tag_configure("lab", foreground=W.LABEL, font=(fam, 11, "bold"))
    for label, desc in t["features"]:
        text.insert("end", label, "lab")
        text.insert("end", "  " + desc + "\n")
    text.configure(state="disabled")
    text.pack(fill="both", expand=True, padx=rp, pady=(14, 0))

    root.bind("<Return>", enter)
    root.protocol("WM_DELETE_WINDOW", enter)
    root._images = images  # keep references alive
    root.lift()
    root.attributes("-topmost", True)
    root.after(600, lambda: root.attributes("-topmost", False))
    root.focus_force()
    if on_close is not None:
        root.bind("<Destroy>", lambda e: on_close() if e.widget is root else None)
    root.mainloop()
    return True


if __name__ == "__main__":
    show_welcome()
