"""Status badges in the left HUD, read from the coloured bar behind each badge.

Two kinds of badge (measured on real frames, 1920x1080 normalised: grid cell 30x36 px, first badge row y 108-144):

* LEVELS - Rash and Poison. The bar grows by two cells per level, there is no number:
      level 1 = 60 px, level 2 = 120 px, level 3 = 180 px          (rash: 3 ticks make it permanent)
      Rash fill olive (R>G>>B) e.g. (89, 74, 22); Poison fill green (G >> R, B) e.g. (25, 66, 50), (50, 132, 100)
* TIMERS - Preg, Ogre, Warp ... Always 6 cells (180 px) wide; the bright part is the time left, the dark part (half
  brightness) the time used up:
      Preg salmon (196, 128, 120)    Ogre yellow-green (171, 193, 80)    Warp magenta (150, 59, 124)
      Weak crimson (155, 14, 62), also 6 cells (a mimic's infection; lowers max HP until Medicine is drunk)

Only the first badge row is read. Works on any frame size with a 16:9 game area (scaled from 1920x1080).
"""
import numpy as np

BASE_W, BASE_H = 1920, 1080
ROW_Y = 111                  # 3 px inside the top edge of the first badge row (the glyphs start lower)
X0, X1 = 20, 900             # where badges can start
CELL = 30                    # px per grid column at 1920 wide; a level is two cells
MIN_RUN = 40                 # shorter runs are noise, not a badge

LEVEL_KINDS = ("rash", "poison")


def classify(rgb):
    """Badge kind from one bar colour (ratios only, so the dark half of a timer bar classifies like the bright half;
    white or grey glyph pixels classify as None)."""
    r0, g0, b0 = (float(v) for v in rgb)
    m = max(r0, g0, b0)
    if m < 25:
        return None
    r, g, b = r0 * 255.0 / m, g0 * 255.0 / m, b0 * 255.0 / m
    if g == 255 and r < 0.62 * g and b > 0.45 * g:
        return "poison"                                   # (25,66,50) -> (96,255,193)
    if r == 255 and 0.7 <= g / r <= 1.0 and b < 0.4 * r:
        return "rash"                                     # (89,74,22) -> (255,212,63)
    if r == 255 and 0.5 <= g / r <= 0.78 and b > 0.85 * g:
        return "preg"                                     # (196,128,120) -> (255,167,157)
    if g == 255 and r >= 0.75 * g and b < 0.6 * g:
        return "ogre"                                     # (171,193,80) -> (221,255,103)
    if r == 255 and g < 0.45 * r and b > 0.7 * r:
        return "warp"                                     # (150,59,124) -> (255,100,211)
    if r == 255 and g < 0.2 * r and 0.3 * r <= b <= 0.55 * r:
        return "weak"                                     # (155,14,62) -> (255,23,102)
    return None


def badges(frame):
    """frame: BGR image -> [{"kind", "px", "level", "left"}] for every badge on the first row, left to right.
    level: bar length in levels (meaningful for rash / poison); left: share of the bar that is bright (timers)."""
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return []
    h, w = frame.shape[:2]
    sx, sy = w / BASE_W, h / BASE_H
    y = min(h - 1, int(round(ROW_Y * sy)))
    row = frame[y, int(X0 * sx):int(X1 * sx)][:, ::-1].astype(int)         # BGR -> RGB
    bright = row.sum(axis=1)
    lit = bright > 60
    out, i, n = [], 0, len(lit)
    while i < n:
        if not lit[i]:
            i += 1
            continue
        j = i
        while j < n and lit[j]:
            j += 1
        if j - i >= MIN_RUN * sx:
            seg, sb = row[i + 2:j - 2], bright[i + 2:j - 2]
            votes = {}                                    # majority of the pixels' kinds: glyph pixels do not vote
            for px in seg:
                k = classify(px)
                if k:
                    votes[k] = votes.get(k, 0) + 1
            kind = max(votes, key=votes.get) if votes else None
            if kind:
                out.append({"kind": kind, "px": int((j - i) / sx),
                            "level": int(round((j - i) / (2 * CELL * sx))),
                            "left": float((sb >= 0.75 * np.percentile(sb, 85)).mean())})
        i = j
    return out


def has_crystal(frame):
    """True when the mint-coloured crystal icon (166, 252, 219) is in the top status row: a crystal is carried."""
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return False
    h, w = frame.shape[:2]
    sx, sy = w / BASE_W, h / BASE_H
    reg = frame[int(30 * sy):int(76 * sy), int(560 * sx):int(1400 * sx)][:, :, ::-1].astype(int)
    m = (np.abs(reg[:, :, 0] - 166) < 28) & (np.abs(reg[:, :, 1] - 252) < 20) & (np.abs(reg[:, :, 2] - 219) < 26)
    return int(m.sum()) >= 60 * sx * sy


def status_levels(frame):
    """{"rash": n, "poison": n, "preg": 1, "weak": 1} for the badges that are present (rash / poison: level 1-3)."""
    out = {}
    for b in badges(frame):
        if b["kind"] in LEVEL_KINDS and b["level"] > 0:
            out[b["kind"]] = b["level"]
        elif b["kind"] in ("preg", "weak"):
            out[b["kind"]] = 1
    return out


def status_timers(frame):
    """{"preg": 0.4, "ogre": 0.7, ...}: share of the time left on timed badges (1.0 = just started)."""
    return {b["kind"]: b["left"] for b in badges(frame) if b["kind"] not in LEVEL_KINDS}
