"""Drive the TTF web application with Playwright and record the screen as timestamped JPEG frames.

Usage: python record.py <work_dir> [--only scene1,scene2]
Requires: a running TTF app on http://localhost:8501 with English as the interface language
(~/.config/ttf/settings.json -> {"language": "en"}), the output of tts.py in <work_dir>/audio and a
local web server for the generated report (started here).

Everything that is heard or read in the video is scheduled against the same wall clock as the frames:
`say()` registers a narration sentence (audio and subtitle cue) at the moment it is called, and the
choreography below is timed around it. The result is written to <work_dir>/rec/events.json.
"""
import asyncio
import base64
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

from playwright.async_api import async_playwright

BASE = "http://localhost:8501"
REPORT_PORT = 8610
W, H = 1536, 776
CHROME = "/opt/pw-browsers/chromium"
ICON = Path(__file__).resolve().parents[2] / "ttf" / "assets" / "ttf_icon.png"
REPORT_TITLE = "Afatinib versus platinum-based chemotherapy in EGFR-mutated NSCLC (simulated data)"

WORK = Path(sys.argv[1]).resolve()
ONLY = None
if "--only" in sys.argv:
    ONLY = set(sys.argv[sys.argv.index("--only") + 1].split(","))
TIMING = json.loads((WORK / "audio" / "timing.json").read_text(encoding="utf-8"))
REC = WORK / "rec"
FRAMES = REC / "frames"
FRAMES.mkdir(parents=True, exist_ok=True)

CURSOR_JS = r"""
(() => {
  if (window.__cursorInstalled) return;
  const install = () => {
    if (!document.documentElement || document.getElementById('__cur')) return;
    window.__cursorInstalled = true;
    const c = document.createElement('div');
    c.id = '__cur';
    c.style.cssText = 'position:fixed;left:0;top:0;width:30px;height:30px;z-index:2147483647;pointer-events:none;' +
      'transform:translate(-200px,-200px);filter:drop-shadow(0 1px 2px rgba(0,0,0,.35));';
    c.innerHTML = '<svg width="30" height="30" viewBox="0 0 24 24"><path d="M3 2l7.5 19 2.6-7.9L21 10.5z" ' +
      'fill="#111" stroke="#fff" stroke-width="1.5" stroke-linejoin="round"/></svg>';
    document.documentElement.appendChild(c);
    addEventListener('mousemove', e => { c.style.transform = 'translate(' + (e.clientX - 4) + 'px,' + (e.clientY - 2) + 'px)'; }, true);
    addEventListener('mousedown', e => {
      const r = document.createElement('div');
      r.style.cssText = 'position:fixed;z-index:2147483646;pointer-events:none;border-radius:50%;' +
        'left:' + (e.clientX - 22) + 'px;top:' + (e.clientY - 22) + 'px;width:44px;height:44px;' +
        'background:rgba(42,120,214,.40);border:2px solid rgba(42,120,214,.9);transform:scale(.3);opacity:1;' +
        'transition:transform .45s ease-out, opacity .45s ease-out;';
      document.documentElement.appendChild(r);
      requestAnimationFrame(() => { r.style.transform = 'scale(1.25)'; r.style.opacity = '0'; });
      setTimeout(() => r.remove(), 600);
    }, true);
  };
  if (document.documentElement) install();
  else document.addEventListener('readystatechange', install);
  document.addEventListener('DOMContentLoaded', install);
})();
"""

SCROLL_JS = """
async ({sel, dy, dur, to}) => {
  const el = sel ? document.querySelector(sel) : document.scrollingElement;
  const start = el.scrollTop;
  let target = to !== null && to !== undefined ? to : start + dy;
  target = Math.max(0, Math.min(target, el.scrollHeight - el.clientHeight));
  const t0 = performance.now();
  await new Promise(res => {
    function f(now) {
      const t = Math.min(1, (now - t0) / dur);
      const e = t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      el.scrollTop = start + (target - start) * e;
      if (t < 1) requestAnimationFrame(f); else res();
    }
    requestAnimationFrame(f);
  });
  return el.scrollTop;
}
"""


def card_html(kind: str, version: str) -> str:
    icon = base64.b64encode(ICON.read_bytes()).decode()
    if kind == "title":
        body = f"""
        <img src="data:image/png;base64,{icon}" style="width:132px;border-radius:18px;box-shadow:0 8px 30px rgba(0,0,0,.35)">
        <h1>Target Trial Facilitator</h1>
        <div class="sub">TTF {version}</div>
        <div class="rule"></div>
        <div class="lead">Application demonstration with simulated data</div>
        <div class="authors">Carlos González-Torres · Eva Madrid · Jean-Gabriel Minonzio</div>
        <div class="inst">Universidad de Valparaíso</div>"""
    else:
        body = f"""
        <img src="data:image/png;base64,{icon}" style="width:104px;border-radius:14px;box-shadow:0 8px 30px rgba(0,0,0,.35)">
        <h1 style="font-size:46px">Target Trial Facilitator</h1>
        <div class="sub">TTF {version} · MIT license</div>
        <div class="rule"></div>
        <div class="lead">github.com/cgt1989/TTF</div>
        <div class="authors">Source code, documentation, demonstration data and citation file (CITATION.cff)</div>
        <div class="note">The demonstration data are simulated and must not be interpreted clinically.<br>
        Unit costs in the economic example are synthetic and are not real prices.</div>"""
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
    html,body{{margin:0;height:100%;background:#10233f}}
    body{{width:{W}px;height:{H}px;font-family:Inter,'Source Sans Pro',sans-serif;color:#fff;
      background:radial-gradient(1200px 700px at 30% 20%,#24507f 0%,#1a3354 45%,#10233f 100%);
      display:flex;align-items:center;justify-content:center;overflow:hidden}}
    .wrap{{text-align:center;opacity:0;transform:translateY(8px);animation:in 1.3s ease-out .2s forwards}}
    .wrap.out{{animation:none;opacity:0;transition:opacity .7s ease-in}}
    @keyframes in{{to{{opacity:1;transform:none}}}}
    h1{{font-size:60px;font-weight:700;letter-spacing:-.8px;margin:24px 0 6px}}
    .sub{{font-size:26px;color:#a9c9f0}}
    .rule{{width:90px;height:3px;background:#2a78d6;margin:30px auto}}
    .lead{{font-size:34px;font-weight:600;margin-bottom:22px}}
    .authors{{font-size:22px;color:#d7e4f5;margin-bottom:6px}}
    .inst{{font-size:20px;color:#a9c9f0}}
    .note{{font-size:19px;color:#cfdcf0;margin-top:26px;line-height:1.55;max-width:900px}}
    </style></head><body><div class="wrap" id="w">{body}</div></body></html>"""


class Say:
    def __init__(self, starts, end):
        self.starts, self.end = starts, end


class Recorder:
    def __init__(self):
        self.frames: list[tuple[int, float]] = []
        self.audio: list[tuple[float, str]] = []
        self.cues: list[tuple[float, float, str]] = []
        self.marks: list[tuple[float, str]] = []
        self.t_stop = 0.0
        self.pg = None
        self.cx, self.cy = W * 0.5, H * 0.55
        self.slack: list[tuple[str, float]] = []

    # ---- narration ------------------------------------------------------------------------------
    def say(self, seg: str, idx=None, delay: float = 0.0, gap: float = 0.3) -> Say:
        t = time.time() + delay
        starts = []
        for i, it in enumerate(TIMING[seg]):
            if idx is not None and i not in (idx if isinstance(idx, (list, tuple, set)) else [idx]):
                continue
            starts.append(t)
            self.audio.append((t, it["wav"]))
            self.cues.append((t, t + it["dur"], it["text"]))
            t += it["dur"] + gap
        self.marks.append((time.time(), f"say:{seg}"))
        return Say(starts, t - gap)

    @staticmethod
    async def until(t: float, tag: str = "", rec=None):
        d = t - time.time()
        if d < 0 and rec is not None and tag:
            rec.slack.append((tag, d))
        await asyncio.sleep(max(0.0, d))

    async def sleep(self, s: float):
        await asyncio.sleep(s)

    # ---- page state -----------------------------------------------------------------------------
    async def idle(self, timeout: float = 240.0) -> float:
        pg = self.pg
        await asyncio.sleep(0.45)
        t0 = time.time()
        while time.time() - t0 < timeout:
            state = await pg.evaluate("document.querySelector('.stApp') && document.querySelector('.stApp').getAttribute('data-test-script-state')")
            stale = await pg.locator('[data-stale="true"]').count()
            if state != "running" and stale == 0:
                await asyncio.sleep(0.45)
                state = await pg.evaluate("document.querySelector('.stApp').getAttribute('data-test-script-state')")
                if state != "running":
                    return time.time() - t0
            await asyncio.sleep(0.2)
        raise TimeoutError("app did not become idle")

    # ---- cursor ---------------------------------------------------------------------------------
    async def move(self, x: float, y: float, dur: float | None = None):
        pg = self.pg
        x = min(max(x, 4), W - 4)
        y = min(max(y, 4), H - 4)
        dist = math.hypot(x - self.cx, y - self.cy)
        if dur is None:
            dur = min(1.3, 0.38 + dist / 1500)
        n = max(10, int(dur * 50))
        # slightly curved path (quadratic Bezier) for a natural hand movement
        mx, my = (self.cx + x) / 2, (self.cy + y) / 2
        nx, ny = -(y - self.cy), (x - self.cx)
        nl = math.hypot(nx, ny) or 1
        bend = min(60, dist * 0.08)
        qx, qy = mx + nx / nl * bend, my + ny / nl * bend
        x0, y0 = self.cx, self.cy
        t_start = time.time()
        for i in range(1, n + 1):
            t = i / n
            e = t * t * (3 - 2 * t)
            px = (1 - e) ** 2 * x0 + 2 * (1 - e) * e * qx + e * e * x
            py = (1 - e) ** 2 * y0 + 2 * (1 - e) * e * qy + e * e * y
            await pg.mouse.move(px, py)
            wait = t_start + dur * t - time.time()
            if wait > 0:
                await asyncio.sleep(wait)
        self.cx, self.cy = x, y

    async def box(self, loc, nth: int = 0):
        el = loc.nth(nth) if nth is not None else loc
        try:
            return await el.bounding_box(timeout=4000)
        except Exception as exc:  # element absent: skip the gesture instead of aborting the recording
            print(f"    [warn] element not found for pointing: {str(exc).splitlines()[0][:90]}", flush=True)
            return None

    async def point(self, loc, fx=0.5, fy=0.5, nth: int = 0, dur=None):
        b = await self.box(loc, nth)
        if b is None:
            return
        await self.move(b["x"] + b["width"] * fx, b["y"] + b["height"] * fy, dur)

    async def sweep(self, loc, pts, nth: int = 0, dur_each: float = 0.9):
        """Move across an element through fractional waypoints [(fx, fy), ...]."""
        for fx, fy in pts:
            await self.point(loc, fx, fy, nth, dur=dur_each)

    async def click_xy(self):
        await self.pg.mouse.down()
        await asyncio.sleep(0.07)
        await self.pg.mouse.up()

    async def click(self, loc, fx=0.5, fy=0.5, nth: int = 0, dur=None, pause: float = 0.18):
        el = loc.nth(nth)
        b = await el.bounding_box()
        if b is None or b["y"] < 8 or b["y"] + b["height"] > H - 8:
            await self.scroll_into_view(el)
            b = await el.bounding_box()
        await self.move(b["x"] + b["width"] * fx, b["y"] + b["height"] * fy, dur)
        await asyncio.sleep(pause)
        await self.click_xy()

    # ---- scrolling ------------------------------------------------------------------------------
    async def scroll(self, dy=0, dur=1.6, to=None, doc=False):
        sel = None if doc else '[data-testid="stMain"]'
        return await self.pg.evaluate(SCROLL_JS, {"sel": sel, "dy": dy, "dur": dur * 1000, "to": to})

    async def scroll_into_view(self, el):
        b = await el.bounding_box()
        if b is None:
            return
        target = b["y"] - H * 0.35
        await self.scroll(dy=target, dur=1.1)

    # ---- helpers used by scenes ---------------------------------------------------------------
    def step_label(self, name: str):
        return self.pg.locator('[data-testid="stSidebar"] label').filter(has_text=re.compile(r"\s" + re.escape(name)))

    async def goto_step(self, name: str):
        await self.click(self.step_label(name), fx=0.35)
        t = await self.idle()
        await self.scroll(to=0, dur=0.01)
        await asyncio.sleep(0.25)
        return t

    def button(self, name: str):
        return self.pg.get_by_role("button", name=re.compile(name))

    async def type_text(self, text: str, delay: int = 38):
        await self.pg.keyboard.type(text, delay=delay)


rec = Recorder()


def MAIN_IMG(pg):
    """Figures of the analysis area (the sidebar logo is also an image)."""
    return pg.locator('[data-testid="stMain"] [data-testid="stImage"] img')


def MAIN_SEL(pg):
    """Select boxes of the analysis area, excluding the floating language selector."""
    return pg.locator('[data-testid="stMain"] [data-testid="stSelectbox"]').filter(has_not_text="English")


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=CHROME, args=["--no-sandbox", "--hide-scrollbars"])
        ctx = await browser.new_context(viewport={"width": W, "height": H}, accept_downloads=True, locale="en-US")
        await ctx.add_init_script(CURSOR_JS)
        pg = await ctx.new_page()
        rec.pg = pg
        client = await ctx.new_cdp_session(pg)

        def on_frame(params):
            idx = len(rec.frames)
            (FRAMES / f"{idx:06d}.jpg").write_bytes(base64.b64decode(params["data"]))
            rec.frames.append((idx, params["metadata"]["timestamp"]))
            asyncio.ensure_future(client.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]}))

        client.on("Page.screencastFrame", on_frame)
        await pg.goto("about:blank")
        await pg.set_content("<body style='margin:0;background:#10233f'></body>")
        await client.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": W, "maxHeight": H, "everyNthFrame": 1})
        await asyncio.sleep(0.6)

        server = subprocess.Popen([sys.executable, "-m", "http.server", str(REPORT_PORT), "--directory", str(REC / "report")],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        (REC / "report").mkdir(exist_ok=True)
        failure = None
        try:
            from ttf import VERSION_LABEL
            if ONLY and "welcome" not in ONLY:
                await boot(pg)
            for scene in SCENES:
                if ONLY and scene.__name__ not in ONLY:
                    continue
                t0 = time.time()
                print(f"scene {scene.__name__}", flush=True)
                await scene(rec, pg, VERSION_LABEL)
                print(f"    took {time.time() - t0:5.1f}s", flush=True)
            await asyncio.sleep(0.8)
        except Exception as exc:
            failure = exc
            print("SCENE FAILED:", repr(exc)[:300], flush=True)
        finally:
            rec.t_stop = time.time()
            try:
                await client.send("Page.stopScreencast")
            except Exception:
                pass
            server.terminate()
            await browser.close()
    (REC / "events.json").write_text(json.dumps({
        "frames": rec.frames, "audio": rec.audio, "cues": rec.cues, "marks": rec.marks, "t_stop": rec.t_stop,
        "slack": rec.slack,
    }), encoding="utf-8")
    print("frames:", len(rec.frames), "slack (negative = actions overran narration):")
    for tag, d in rec.slack:
        print(f"   {tag:28s} {d:6.1f}s")


# =================================================================================================
# Scenes
# =================================================================================================


async def boot(pg):
    """Silent fast setup used only when testing individual scenes."""
    await pg.goto(BASE)
    await pg.wait_for_selector("text=Welcome to TTF", timeout=90000)
    await rec.idle()
    await pg.get_by_role("button", name=re.compile("Enter")).click()
    await rec.idle()
    await rec.step_label("1. Data").first.click()
    await rec.idle()
    await pg.get_by_role("button", name=re.compile("Load simulated demonstration data")).click()
    await rec.idle()


async def title(r: Recorder, pg, version):
    await pg.set_content(card_html("title", version))
    s = r.say("title", delay=1.0)
    await r.until(s.end + 0.9)
    await pg.evaluate("document.getElementById('w').classList.add('out')")
    await asyncio.sleep(0.9)


async def welcome(r: Recorder, pg, version):
    await pg.goto(BASE)
    await pg.wait_for_selector("text=Welcome to TTF", timeout=90000)
    await pg.wait_for_selector("text=Eligible population", timeout=90000)
    await r.idle()
    await asyncio.sleep(0.6)
    await r.move(W * 0.55, H * 0.45, 0.01)
    s = r.say("welcome", delay=0.6)
    dlg = pg.locator('[role="dialog"]')
    await asyncio.sleep(1.2)
    await r.sweep(dlg, [(0.60, 0.20), (0.62, 0.34), (0.64, 0.46), (0.64, 0.58), (0.64, 0.70)], dur_each=2.2)
    await r.until(s.end + 0.5, "welcome", r)
    await r.click(r.button(r"Enter"), dur=0.9)
    await r.idle()
    await asyncio.sleep(0.6)


async def guide(r: Recorder, pg, version):
    s = r.say("guide")
    sidebar = pg.locator('[data-testid="stSidebar"] [role="radiogroup"]')
    await r.sweep(sidebar, [(0.25, 0.04), (0.25, 0.30), (0.25, 0.55), (0.25, 0.80), (0.25, 0.97)], dur_each=1.25)
    await r.until(s.starts[1], "guide.0", r)
    await r.move(W * 0.62, H * 0.5, 0.8)
    await r.scroll(dy=520, dur=5.5)
    await r.scroll(dy=560, dur=5.0)
    await r.until(s.end + 0.6, "guide.1", r)


async def data(r: Recorder, pg, version):
    await r.goto_step("1. Data")
    s = r.say("data")
    await r.click(r.button(r"Load simulated demonstration data"), dur=1.4)
    await r.idle()
    metrics = pg.locator('[data-testid="stMetric"]')
    await r.sweep(metrics, [(0.72, 0.35)], nth=0, dur_each=0.9)
    await r.until(s.starts[1] - 3.0, "data.0", r)
    await r.sweep(metrics, [(0.72, 0.35)], nth=1, dur_each=1.0)
    await r.sweep(metrics, [(0.72, 0.35)], nth=2, dur_each=1.0)
    await r.until(s.starts[1] + 5.5)
    sha = pg.get_by_text(re.compile("SHA-256"))
    await r.point(sha, 0.4, 0.5, dur=1.0)
    await r.scroll(dy=330, dur=2.0)
    grid = pg.locator('[data-testid="stDataFrame"]')
    await r.sweep(grid, [(0.12, 0.10), (0.45, 0.30), (0.20, 0.55), (0.5, 0.80)], dur_each=1.4)
    await r.until(s.end + 0.7, "data.1", r)


async def population(r: Recorder, pg, version):
    await r.goto_step("2. Population")
    s = r.say("population")
    grid = pg.locator('[data-testid="stDataEditor"], [data-testid="stDataFrame"]').first
    await r.sweep(grid, [(0.10, 0.18), (0.33, 0.35), (0.40, 0.52), (0.55, 0.69), (0.60, 0.69)], dur_each=1.5)
    await r.until(s.starts[1] - 0.2, "population.0", r)
    img = MAIN_IMG(pg).first
    b = await img.bounding_box()
    if b and b["y"] + b["height"] > H - 10:
        await r.scroll(dy=b["y"] + b["height"] - H + 80, dur=1.4)
    await r.sweep(img, [(0.5, 0.18), (0.50, 0.52), (0.30, 0.90), (0.70, 0.90)], dur_each=1.8)
    await r.until(s.starts[2] - 0.3, "population.1", r)
    alert = pg.locator('[data-testid="stAlert"]').first
    await r.scroll_into_view(alert)
    await r.point(alert, 0.35, 0.5, dur=1.0)
    await r.until(s.end + 0.6, "population.2", r)


async def timezero(r: Recorder, pg, version):
    await r.goto_step("3. Time zero")
    s = r.say("timezero")
    sel = MAIN_SEL(pg)
    await r.sweep(sel, [(0.5, 0.6)], nth=0, dur_each=1.0)
    await r.sweep(sel, [(0.5, 0.6)], nth=1, dur_each=1.4)
    await r.sweep(sel, [(0.5, 0.6)], nth=2, dur_each=1.4)
    await r.until(s.end + 0.5, "timezero", r)


async def treatment(r: Recorder, pg, version):
    await r.goto_step("4. Treatment")
    s = r.say("treatment")
    m = pg.locator('[data-testid="stMetric"]')
    await r.sweep(m, [(0.72, 0.35)], nth=0, dur_each=1.0)
    await r.sweep(m, [(0.72, 0.35)], nth=1, dur_each=1.0)
    await r.sweep(m, [(0.72, 0.35)], nth=2, dur_each=1.0)
    await r.until(s.end + 0.5, "treatment", r)


async def outcome(r: Recorder, pg, version):
    await r.goto_step("5. Outcome")
    s = r.say("outcome")
    sel = MAIN_SEL(pg)
    await r.sweep(sel, [(0.5, 0.6)], nth=0, dur_each=1.0)
    await r.sweep(sel, [(0.5, 0.6)], nth=4, dur_each=1.4)
    await r.scroll(dy=420, dur=2.0)
    m = pg.locator('[data-testid="stMetric"]')
    await r.sweep(m, [(0.72, 0.35)], nth=0, dur_each=1.2)
    await r.sweep(m, [(0.72, 0.35)], nth=3, dur_each=1.2)
    await r.until(s.end + 0.5, "outcome", r)


async def covariates(r: Recorder, pg, version):
    await r.goto_step("6. Baseline covariates")
    s = r.say("covariates")
    box = pg.locator('[data-testid="stExpander"], [data-testid="stVerticalBlockBorderWrapper"]').first
    await r.move(W * 0.62, H * 0.38, 1.0)
    await r.scroll(dy=210, dur=3.0)
    await r.until(s.starts[1] - 0.3, "covariates.0", r)
    await r.scroll(dy=330, dur=2.2)
    grid = pg.locator('[data-testid="stDataEditor"], [data-testid="stDataFrame"]').first
    gb = await grid.bounding_box()
    if gb:
        await r.sweep(grid, [(0.62, 0.12), (0.62, 0.45), (0.62, 0.78)], dur_each=1.6)
    await r.until(s.starts[2] - 0.4, "covariates.1", r)
    img = MAIN_IMG(pg).first
    ib = await img.bounding_box()
    await r.scroll(dy=ib["y"] - 80 if ib else 520, dur=2.4)
    ib = await img.bounding_box()
    await r.sweep(img, [(0.2, 0.15), (0.45, 0.45), (0.28, 0.80)], dur_each=1.8)
    await r.until(s.starts[3] - 0.2, "covariates.2", r)
    await r.sweep(img, [(0.55, 0.50), (0.80, 0.30)], dur_each=1.8)
    await r.until(s.end + 0.6, "covariates.3", r)


async def ps(r: Recorder, pg, version):
    await r.goto_step("7. Propensity score")
    s = r.say("ps")
    m = pg.locator('[data-testid="stMetric"]')
    await r.sweep(m, [(0.72, 0.35)], nth=0, dur_each=1.0)
    grid = pg.locator('[data-testid="stDataFrame"]').first
    await r.scroll(dy=300, dur=2.0)
    await r.sweep(grid, [(0.15, 0.15), (0.55, 0.45), (0.8, 0.8)], dur_each=1.8)
    await r.until(s.starts[1] - 0.3, "ps.0", r)
    await r.scroll(dy=900, dur=3.0)
    img = MAIN_IMG(pg).last
    await r.sweep(img, [(0.2, 0.5), (0.5, 0.5), (0.8, 0.5)], dur_each=2.2)
    await r.until(s.end + 0.6, "ps.1", r)


async def weighting(r: Recorder, pg, version):
    await r.goto_step("8. Weighting")
    s = r.say("weighting")
    sel = MAIN_SEL(pg)
    await r.sweep(sel, [(0.4, 0.6)], nth=0, dur_each=1.0)
    await r.sweep(sel, [(0.4, 0.6)], nth=1, dur_each=1.6)
    await r.until(s.starts[1] + 0.5, "weighting.0", r)
    tog = pg.locator('label').filter(has_text="Live code")
    await r.click(tog, fx=0.15, dur=1.2)
    await r.idle()
    await asyncio.sleep(0.8)
    code = pg.locator('[data-testid="stCode"]').first
    await r.sweep(code, [(0.3, 0.25), (0.45, 0.65)], dur_each=1.3)
    py = pg.locator('label').filter(has_text="Python")
    await r.click(py, fx=0.2, dur=0.9)
    await r.idle()
    await r.sweep(code, [(0.3, 0.3), (0.55, 0.7)], dur_each=1.2)
    await r.until(s.starts[2] - 2.6, "weighting.1", r)
    await r.click(tog, fx=0.15, dur=1.2)
    await r.idle()
    await r.until(s.starts[2] - 0.2)
    await r.scroll(dy=330, dur=2.0)
    rad = pg.locator('[data-testid="stRadio"]').first
    await r.sweep(rad, [(0.12, 0.25), (0.25, 0.55), (0.25, 0.9)], dur_each=1.4)
    trim = pg.locator('[data-testid="stRadio"]').nth(1)
    await r.sweep(trim, [(0.12, 0.3), (0.2, 0.7)], dur_each=1.4)
    await r.until(s.end + 0.6, "weighting.2", r)


async def diagnostics(r: Recorder, pg, version):
    await r.goto_step("9. Diagnostics")
    s = r.say("diagnostics")
    m = pg.locator('[data-testid="stMetric"]')
    await r.sweep(m, [(0.72, 0.35)], nth=1, dur_each=1.0)
    grid = pg.locator('[data-testid="stDataFrame"]').first
    await r.sweep(grid, [(0.3, 0.2), (0.5, 0.4), (0.72, 0.58), (0.72, 0.62)], dur_each=1.5)
    await r.until(s.starts[1] - 0.4, "diagnostics.0", r)
    await r.scroll(dy=480, dur=2.2)
    await r.move(W * 0.62, H * 0.5, 1.0)
    await r.until(s.starts[2] - 0.5, "diagnostics.1", r)
    await r.scroll(dy=330, dur=2.2)
    img = MAIN_IMG(pg).first
    await r.sweep(img, [(0.35, 0.2), (0.35, 0.6), (0.7, 0.3), (0.8, 0.5)], dur_each=1.8)
    await r.until(s.end + 0.6, "diagnostics.2", r)


async def survival(r: Recorder, pg, version):
    await r.goto_step("10. Survival analysis")
    s = r.say("survival")
    m = pg.locator('[data-testid="stMetric"]')
    await r.scroll(dy=240, dur=1.4)
    await r.sweep(m, [(0.72, 0.35)], nth=0, dur_each=1.0)
    await r.sweep(m, [(0.72, 0.35)], nth=1, dur_each=3.5)
    await r.sweep(m, [(0.72, 0.35)], nth=2, dur_each=3.5)
    await r.until(s.starts[1] - 0.3, "survival.0", r)
    await r.scroll(dy=260, dur=2.0)
    img = MAIN_IMG(pg).first
    await r.sweep(img, [(0.3, 0.3), (0.35, 0.65), (0.75, 0.3), (0.8, 0.65)], dur_each=1.2)
    await r.until(s.starts[2] - 0.3, "survival.1", r)
    await r.scroll(dy=900, dur=2.8)
    img2 = MAIN_IMG(pg).nth(2)
    await r.sweep(img2, [(0.3, 0.4), (0.6, 0.6), (0.8, 0.5)], dur_each=2.4)
    await r.until(s.starts[3] - 0.2, "survival.2", r)
    await r.until(s.end + 0.6, "survival.3", r)


async def sensitivity(r: Recorder, pg, version):
    await r.goto_step("11. Sensitivity analysis")
    s = r.say("sensitivity")
    await r.scroll(dy=160, dur=1.2)
    await r.move(W * 0.50, H * 0.40, 1.0)
    await r.until(s.starts[0] + 11.0)
    await r.click(r.button(r"Run sensitivity analyses"), dur=1.4)
    await r.idle()
    await r.scroll(dy=380, dur=2.2)
    grid = pg.locator('[data-testid="stDataFrame"]').first
    await r.until(s.starts[1] - 0.2, "sensitivity.0", r)
    await r.sweep(grid, [(0.62, 0.15), (0.62, 0.35), (0.62, 0.55), (0.62, 0.75), (0.62, 0.9)], dur_each=2.6)
    await r.until(s.end + 0.6, "sensitivity.1", r)


async def multiverse(r: Recorder, pg, version):
    await r.goto_step("11b. Multiverse")
    s = r.say("multiverse", idx=0)
    tog = pg.locator('label').filter(has_text="Include the multiverse")
    await r.click(tog, fx=0.2, dur=1.0)
    await r.idle()
    for lab in ["Weighting methods", "Weight truncation"]:
        box = pg.locator('[data-testid="stMultiSelect"]').filter(has_text=lab)
        await r.click(box, fx=0.45, dur=0.8)
        await asyncio.sleep(0.35)
        opt = pg.locator('[role="option"]').first
        await r.click(opt, dur=0.6)
        await asyncio.sleep(0.3)
        await pg.keyboard.press("Escape")
        await r.idle()
    await r.click(r.button(r"Run multiverse"), dur=0.9)
    await r.idle()
    await r.until(s.end + 0.3, "multiverse.0", r)
    s2 = r.say("multiverse", idx=1)
    await r.scroll(dy=380, dur=2.2)
    m = pg.locator('[data-testid="stMetric"]')
    await r.sweep(m, [(0.72, 0.35)], nth=1, dur_each=1.0)
    await r.sweep(m, [(0.72, 0.35)], nth=2, dur_each=1.4)
    await r.scroll(dy=330, dur=2.4)
    img = MAIN_IMG(pg).first
    await r.sweep(img, [(0.2, 0.3), (0.5, 0.35), (0.8, 0.3), (0.5, 0.7)], dur_each=2.4)
    await r.until(s2.end + 0.6, "multiverse.1", r)


async def cea(r: Recorder, pg, version):
    await r.goto_step("12. Cost-effectiveness")
    s = r.say("cea", idx=0)
    tog = pg.locator('label').filter(has_text="Include a cost-effectiveness analysis")
    await r.click(tog, fx=0.2, dur=1.0)
    await r.idle()
    await r.move(W * 0.34, H * 0.30, 1.0)
    await r.move(W * 0.34, H * 0.44, 1.8)
    await r.move(W * 0.62, H * 0.30, 1.8)
    await r.move(W * 0.84, H * 0.44, 1.8)
    await r.until(s.end + 0.4, "cea.0", r)
    s1 = r.say("cea", idx=1)
    seg = lambda name: pg.locator('label').filter(has_text=re.compile(re.escape(name)))
    await r.click(seg("4. Cost data"), dur=1.2)
    await r.idle()
    await r.scroll(dy=200, dur=1.6)
    await r.move(W * 0.55, H * 0.45, 1.2)
    await r.until(s1.starts[0] + 7.0)
    await r.click(seg("5. Effectiveness measure"), dur=1.2)
    await r.idle()
    await r.move(W * 0.55, H * 0.55, 1.2)
    await r.until(s1.end + 0.4, "cea.1", r)
    s2 = r.say("cea", idx=2)
    await r.click(seg("7. Base case"), dur=1.2)
    await r.idle()
    await r.scroll(dy=180, dur=1.6)
    await r.sweep(pg.locator('[data-testid="stMetric"]'), [(0.72, 0.35)], nth=0, dur_each=1.4)
    await r.sweep(pg.locator('[data-testid="stMetric"]'), [(0.72, 0.35)], nth=2, dur_each=1.8)
    await r.until(s2.starts[0] + 9.5)
    await r.click(seg("9. Probabilistic analysis"), dur=1.4)
    await r.idle()
    await r.until(s2.starts[0] + 12.5)
    await r.click(seg("10. Results"), dur=1.2)
    await r.idle()
    await r.scroll(dy=420, dur=2.4)
    await r.move(W * 0.5, H * 0.55, 1.2)
    await r.until(s2.end + 0.6, "cea.2", r)


async def report(r: Recorder, pg, version):
    await r.goto_step("13. Report")
    s = r.say("report", idx=0)
    title_in = pg.get_by_label("Title")
    await r.click(title_in, dur=1.0)
    await pg.keyboard.press("Control+A")
    await asyncio.sleep(0.2)
    await r.type_text(REPORT_TITLE, delay=34)
    await pg.keyboard.press("Tab")
    await r.idle()
    await r.scroll(to=0, dur=0.4)
    await r.move(W * 0.62, H * 0.52, 0.8)
    await r.until(s.end + 0.2, "report.0", r)
    await r.click(r.button(r"Run final analysis"), dur=1.3)
    t_click = time.time()
    await r.idle()
    t_done = time.time()
    # the wait for the computation is cut in the assembly step (no narration is played during it)
    if t_done - t_click > 7:
        r.marks += [(t_click + 2.5, "cut:start"), (t_done - 1.5, "cut:end")]
    s1 = r.say("report", idx=1, delay=0.8)      # speech starts when the results and downloads appear
    await asyncio.sleep(0.5)
    await r.scroll(dy=260, dur=1.6)
    btns = pg.locator('[data-testid="stDownloadButton"] button')
    await r.sweep(btns, [(0.5, 0.5)], nth=0, dur_each=1.0)
    for i in range(1, min(await btns.count(), 7)):
        await r.sweep(btns, [(0.5, 0.5)], nth=i, dur_each=0.7)
    # save the HTML report from the application itself
    async with pg.expect_download() as dl:
        await r.click(pg.get_by_role("button", name=re.compile(r"Report \(HTML\)")), dur=1.0)
    d = await dl.value
    await d.save_as(str(REC / "report" / "report.html"))
    await r.until(s1.end + 0.5, "report.1", r)


async def report_html(r: Recorder, pg, version):
    await pg.goto(f"http://localhost:{REPORT_PORT}/report.html")
    await pg.wait_for_load_state("load")
    await asyncio.sleep(1.0)
    await r.move(W * 0.78, H * 0.55, 0.01)
    s = r.say("report_html")
    heads = await pg.evaluate("""() => Array.from(document.querySelectorAll('h1,h2,h3')).map(h => [h.textContent.trim(), h.getBoundingClientRect().top + window.scrollY])""")
    y = {t: v for t, v in heads}

    def find(prefix):
        for t, v in heads:
            if t.startswith(prefix):
                return v
        return None

    async def go(prefix, dur=2.2, off=-60):
        v = find(prefix)
        if v is not None:
            await r.scroll(to=v + off, dur=dur, doc=True)

    await asyncio.sleep(1.0)
    await go("Results summary")
    await asyncio.sleep(1.2)
    await go("Target trial specification", 2.0)
    await asyncio.sleep(0.8)
    await r.until(s.starts[1] - 0.2, "report_html.0", r)
    await go("Weighted Kaplan-Meier", 2.4)
    await asyncio.sleep(0.8)
    await go("Cost-effectiveness analysis (optional)", 2.4)
    await asyncio.sleep(0.8)
    await go("Interpretation", 2.2)
    await asyncio.sleep(0.6)
    await go("TARGET checklist", 2.2)
    await asyncio.sleep(1.2)
    await go("CHEERS 2022", 2.0) if find("CHEERS 2022") else None
    await r.until(s.end + 0.8, "report_html.1", r)


async def end(r: Recorder, pg, version):
    await pg.goto("about:blank")
    await pg.set_content(card_html("end", version))
    s = r.say("end", delay=1.0)
    await r.until(s.end + 1.8)


SCENES = [title, welcome, guide, data, population, timezero, treatment, outcome, covariates, ps, weighting,
          diagnostics, survival, sensitivity, multiverse, cea, report, report_html, end]

if __name__ == "__main__":
    asyncio.run(main())
