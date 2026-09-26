"""Target Trial Facilitator (TTF) icon.

Three Kaplan-Meier panels of increasing size placed diagonally from the lower
left to the upper right corner, with the acronym TTF underneath, inside a
rounded square. The same geometry is rendered as SVG (report, web) and PNG
(application icon).
"""

from __future__ import annotations

import os

INK = "#0d366b"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
PAPER = "#ffffff"

# Panels: (x0, y_top, width, height, rising) in a 100 x 100 canvas (y grows downwards).
PANELS = [
    (13.0, 58.0, 19.0, 25.0, False),
    (36.0, 33.0, 24.0, 35.0, True),
    (63.0, 10.0, 28.0, 46.0, False),
]
_UPPER = [(0.06, 0.86), (0.30, 0.86), (0.30, 0.68), (0.55, 0.68), (0.55, 0.52), (0.80, 0.52), (0.80, 0.42), (1.0, 0.42)]
_LOWER = [(0.06, 0.64), (0.25, 0.64), (0.25, 0.44), (0.50, 0.44), (0.50, 0.30), (0.74, 0.30), (0.74, 0.18), (1.0, 0.18)]


def _curves(x0, y_top, w, h, rising):
    out = []
    for pts, col in ((_UPPER, BLUE), (_LOWER, ORANGE)):
        poly = []
        for u, v in pts:
            vv = (1.0 - v) if rising else v
            poly.append((x0 + u * w * 0.94 + 0.06 * w, y_top + (1.0 - vv) * h))
        out.append((poly, col))
    return out


def _axes(x0, y_top, w, h):
    return [(x0, y_top), (x0, y_top + h), (x0 + w, y_top + h)]


def svg(size: int = 256) -> str:
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="{size}" height="{size}" '
             f'role="img" aria-label="Target Trial Facilitator (TTF)">',
             f'<rect x="3" y="3" width="94" height="94" rx="17" ry="17" fill="{PAPER}" stroke="{INK}" stroke-width="3.2"/>']
    for x0, y_top, w, h, rising in PANELS:
        sw = 1.2 + 0.035 * w
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in _axes(x0, y_top, w, h))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{INK}" stroke-width="{sw:.2f}" stroke-linecap="round" stroke-linejoin="round"/>')
        for poly, col in _curves(x0, y_top, w, h, rising):
            pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in poly)
            parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw * 1.05:.2f}" '
                         f'stroke-linecap="round" stroke-linejoin="round"/>')
    parts.append(f'<text x="77" y="87" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-weight="700" '
                 f'font-size="17" letter-spacing="1.5" fill="{INK}">TTF</text>')
    parts.append("</svg>")
    return "".join(parts)


def draw_png(path: str, size: int = 256, weight: float = 1.0) -> str:
    """Render the icon as PNG. ``weight`` thickens strokes for very small sizes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig = plt.figure(figsize=(size / 100, size / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(100, 0)
    ax.set_axis_off()
    scale = size / 100 * 0.72 * weight  # stroke width in points per canvas unit
    ax.add_patch(FancyBboxPatch((3 + 8.5, 3 + 8.5), 94 - 17, 94 - 17, boxstyle="round,pad=8.5", fc=PAPER, ec=INK, lw=3.2 * scale))
    for x0, y_top, w, h, rising in PANELS:
        sw = (1.2 + 0.035 * w) * scale
        xs, ys = zip(*_axes(x0, y_top, w, h))
        ax.plot(xs, ys, color=INK, lw=sw, solid_capstyle="round", solid_joinstyle="round")
        for poly, col in _curves(x0, y_top, w, h, rising):
            xs, ys = zip(*poly)
            ax.plot(xs, ys, color=col, lw=sw * 1.05, solid_capstyle="round", solid_joinstyle="round")
    ax.text(77, 87, "TTF", ha="center", va="baseline", fontsize=17 * size / 100 * 0.72, fontweight="bold", color=INK,
            family="DejaVu Sans")
    fig.savefig(path, dpi=100, transparent=True)
    plt.close(fig)
    return path


def asset_path(name: str) -> str:
    return os.path.join(os.path.dirname(__file__), "assets", name)


ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)


def draw_ico(path: str) -> str:
    """Windows icon with every standard size. Small sizes use thicker strokes to stay legible."""
    import tempfile

    from PIL import Image

    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        for s in ICO_SIZES:
            weight = {16: 2.4, 24: 1.9, 32: 1.5, 48: 1.2}.get(s, 1.0)
            src = os.path.join(tmp, f"icon_{s}.png")
            draw_png(src, 8 * s, weight)  # render large, then downsample for anti-aliasing
            frames.append(Image.open(src).convert("RGBA").resize((s, s), Image.LANCZOS))
    frames[-1].save(path, format="ICO", sizes=[(s, s) for s in ICO_SIZES], append_images=frames[:-1])
    return path


def _font(size: int, bold: bool = False):
    from PIL import ImageFont

    import matplotlib

    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", name)
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def draw_splash(path: str) -> str:
    """Loading image shown by the executable while it unpacks."""
    from PIL import Image, ImageDraw

    from ttf.version import APP_ACRONYM, APP_NAME, __version__

    w, h = 520, 260
    img = Image.new("RGB", (w, h), "#16324f")
    d = ImageDraw.Draw(img)
    icon_path = asset_path("ttf_icon_96.png")
    if not os.path.exists(icon_path):
        draw_png(icon_path, 96)
    icon = Image.open(icon_path).convert("RGBA")
    img.paste(icon, (34, (h - 96) // 2 - 16), icon)
    d.text((154, 62), APP_ACRONYM, font=_font(44, True), fill="#ffffff")
    d.text((156, 118), APP_NAME, font=_font(17), fill="#dbe6f2")
    d.text((156, 146), f"versión {__version__}", font=_font(13), fill="#a9bfd8")
    d.text((34, h - 40), "Iniciando la aplicación...", font=_font(13), fill="#a9bfd8")
    img.save(path)
    return path


def write_assets() -> None:
    os.makedirs(os.path.dirname(asset_path("x")), exist_ok=True)
    with open(asset_path("ttf_icon.svg"), "w", encoding="utf-8") as fh:
        fh.write(svg())
    draw_png(asset_path("ttf_icon.png"), 256)
    draw_png(asset_path("ttf_favicon.png"), 64)
    draw_png(asset_path("ttf_icon_96.png"), 96)
    draw_ico(asset_path("ttf_icon.ico"))
    draw_splash(asset_path("ttf_splash.png"))


if __name__ == "__main__":
    write_assets()
