"""
Reading the marks in a register's cells.

Three mark styles are supported (chosen by the faculty):

  pab    "P" present / "AB" absent
  pa     "P" present / "A" absent
  count  running count: each present day the student's number goes up by one
         ("1 2 3 ..."); an absent day is written as "A" or as the same number
         again ("3 3").

For the running count no digit recognition is needed: an "A" is recognised by
its ink colour (absences are usually written in red) and its shape, and a
repeated number is recognised by comparing the last digit with the student's
previous number (present -> the last digit changes, absent -> it repeats).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract

from .recognize import MarkClassifier


@dataclass
class Cell:
    blank: bool
    ink: float
    redness: float
    glyph: np.ndarray | None      # last digit / mark, normalised 24x24 float
    crop: np.ndarray               # BGR crop for display
    width_ratio: float = 0.0
    n_parts: int = 0


def cell_crop(reg, box, grow: float = 0.18):
    x0, y0, x1, y1 = box
    h = y1 - y0
    return reg.crop((x0 + 2, int(y0 - grow * h), x1 - 2, int(y1 + grow * h)), color=True)


def _components(mask: np.ndarray):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    H, W = mask.shape
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < max(10, 0.004 * H * W):
            continue
        if h > 0.85 * H and w <= max(3, 0.08 * W):     # vertical ruling remnant
            continue
        if w > 0.85 * W and h <= max(3, 0.12 * H):     # horizontal ruling remnant
            continue
        if (y + h >= H - 1 or y <= 0) and h < 0.3 * H:  # fragment of the neighbouring row
            continue
        out.append((x, y, w, h, a, i))
    return out, lab


def _glyph(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask)
    c = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
    h, w = c.shape
    s = max(h, w)
    sq = np.zeros((s, s), np.uint8)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = c
    sq = cv2.dilate(sq, np.ones((max(1, s // 10),) * 2, np.uint8))
    g = cv2.resize(sq, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    g -= g.mean()
    n = np.linalg.norm(g)
    return g / n if n > 0 else g


def read_cell(crop: np.ndarray) -> Cell:
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if g.size == 0:
        return Cell(True, 0, 0, None, crop)
    paper = np.percentile(g, 85)
    mask = (g < paper - 40).astype(np.uint8)
    comps, lab = _components(mask)
    keep = np.isin(lab, [c[5] for c in comps]) if comps else np.zeros_like(mask, bool)
    ink = float(keep.mean())
    if ink < 0.012 or not comps:
        return Cell(True, ink, 0, None, crop)
    px = crop[keep].astype(np.float32)
    pp = crop[g >= paper - 10].astype(np.float32)
    pb, pg, pr = (pp.mean(0) if len(pp) else np.array([200, 200, 200]))
    b, gg, r = px[:, 0].mean(), px[:, 1].mean(), px[:, 2].mean()
    # how much redder the ink is than the paper (cancels warm lighting)
    redness = float((r - pr) - ((gg - pg) + (b - pb)) / 2)
    comps.sort(key=lambda c: c[0])
    xs0 = min(c[0] for c in comps)
    xs1 = max(c[0] + c[2] for c in comps)
    ys0 = min(c[1] for c in comps)
    ys1 = max(c[1] + c[3] for c in comps)
    width_ratio = (xs1 - xs0) / max(1, ys1 - ys0)
    # the last digit: the right-most group of components
    xr = comps[-1][0]
    last = np.isin(lab, [c[5] for c in comps if c[0] + c[2] > xr + 1])
    return Cell(False, ink, redness, _glyph(last), crop, width_ratio, len(comps))


def similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Normalised correlation of two glyphs, allowing a small shift."""
    if a is None or b is None:
        return 0.0
    best = -1.0
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            s = float((np.roll(np.roll(a, dy, 0), dx, 1) * b).sum())
            best = max(best, s)
    return best


def red_threshold(cells: list[Cell]) -> float | None:
    """Split the register's ink colours into two groups (e.g. blue numbers and
    red A's). Returns the dividing redness, or None if there's only one colour."""
    v = np.array([c.redness for c in cells if not c.blank], np.float32)
    if len(v) < 10:
        return None
    lo, hi = np.percentile(v, 10), np.percentile(v, 90)
    if hi - lo < 10:
        return None
    t = (lo + hi) / 2
    for _ in range(20):
        a, b = v[v < t], v[v >= t]
        if not len(a) or not len(b):
            return None
        t2 = (a.mean() + b.mean()) / 2
        if abs(t2 - t) < 0.1:
            break
        t = t2
    a, b = v[v < t], v[v >= t]
    # two real groups: well separated relative to their spread
    if len(b) < 0.02 * len(v) or (b.mean() - a.mean()) < 2.5 * (a.std() + b.std()) / 2:
        return None
    return float(t)


def is_letter_a(cell: Cell) -> float:
    """Shape-only check for a handwritten 'A' (used when ink colour can't tell)."""
    crop = cell.crop
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    big = cv2.resize(g, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    big = cv2.copyMakeBorder(big, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=int(np.percentile(g, 90)))
    try:
        t = pytesseract.image_to_string(big, config="--psm 8 --oem 1 -c tessedit_char_whitelist=0123456789A").strip()
    except Exception:
        t = ""
    if t == "A":
        return 0.8
    if "A" in t:
        return 0.55
    if t.isdigit():
        return 0.15
    return 0.4


@dataclass
class Decision:
    mark: str | None       # "P" / "AB" / None
    confidence: float
    reason: str = ""


def decide_count(row: list[Cell], target: int, red_t: float | None,
                 has_a: bool = True) -> Decision:
    """Decide present/absent for column `target` of a running-count row.

    has_a: the register marks absences with "A" (then any number means present
    and a repeated-looking number is only flagged). Without "A"s, an absence is
    the same number written again.
    """
    def kind(c: Cell):
        if c.blank:
            return "blank", 0.0
        if red_t is not None:
            if c.redness >= red_t:
                return "A", min(1.0, 0.6 + (c.redness - red_t) / 40)
            return "num", min(1.0, 0.6 + (red_t - c.redness) / 40)
        pa = is_letter_a(c) if has_a else 0.1
        return ("A", pa) if pa >= 0.5 else ("num", 1 - pa)

    c = row[target]
    k, kc = kind(c)
    if k == "blank":
        return Decision(None, 0.0, "Blank – no mark found")
    if k == "A":
        if kc < 0.7 and is_letter_a(c) >= 0.55:   # colour borderline, shape agrees
            kc = 0.8
        return Decision("AB", kc, "" if kc >= 0.7 else "Unsure if this is an 'A'")
    prev = None
    for j in range(target - 1, -1, -1):
        kj, _ = kind(row[j])
        if kj == "num":
            prev = row[j]
            break
    if kc < 0.7 and red_t is not None and is_letter_a(c) >= 0.55:
        return Decision("AB", 0.5, "Unsure if this is an 'A' or a number")
    if prev is None:
        return Decision("P", kc * 0.95, "")
    sim = similarity(c.glyph, prev.glyph)
    if has_a:
        if sim >= 0.82:
            return Decision("P", 0.4, "Looks like the same number as the previous day – please check")
        return Decision("P", kc, "")
    # repeated-number convention
    if sim >= 0.85:
        return Decision("AB", min(1.0, 0.6 + (sim - 0.85) * 3), "")
    if sim >= 0.6:
        return Decision("AB" if sim >= 0.72 else "P", 0.3,
                        "Can't tell if the number repeats the previous day – please check")
    return Decision("P", min(kc, 0.6 + (0.6 - sim)), "")


_pa_clf = MarkClassifier()


def decide_letters(cell: Cell, scheme: str, threshold: float = 0.8) -> Decision:
    if cell.blank:
        return Decision(None, 0.0, "Blank – no mark found")
    g = cv2.cvtColor(cell.crop, cv2.COLOR_BGR2GRAY)
    if scheme == "pab":
        r = _pa_clf.classify(g)
        return Decision(r.label, r.confidence, "; ".join(r.reasons))
    return decide_pa(g, threshold)


def decide_pa(gray: np.ndarray, threshold: float = 0.8) -> Decision:
    """P vs A. Shape: A has two legs (wide at the bottom, narrow at the top);
    P has a bowl at the top and a single stem below. Plus Tesseract."""
    from .recognize import _ink_mask
    ink = _ink_mask(gray)
    # remove ruled lines that touch the letter (they'd look like a wide base)
    H_, W_ = ink.shape
    hl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, int(W_ * 0.45)), 1)))
    ink = cv2.subtract(ink, cv2.dilate(hl, np.ones((3, 3), np.uint8)))
    ys, xs = np.where(ink > 0)
    if len(xs) == 0:
        return Decision(None, 0.0, "Blank – no mark found")
    box = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0
    h, w = box.shape
    if h < 6:
        return Decision(None, 0.0, "Only a dot / stray mark")

    # width of the ink on each pixel row: an A widens towards the bottom (two
    # legs), a P is widest at the top (the bowl) with one stem below
    rw = []
    for r in box:
        c = np.where(r)[0]
        rw.append(c.max() - c.min() + 1 if len(c) else 0)
    rw = np.array(rw, float) / max(w, h)
    top, bot = rw[: max(1, int(h * 0.3))].mean(), rw[int(h * 0.7):].mean()
    legs = np.mean([len(np.where(np.diff(np.r_[0, r.astype(int), 0]) == 1)[0]) for r in box[int(h * 0.7):]])
    s_shape = 1 / (1 + np.exp(-12 * (bot - top)))
    if legs >= 1.8:
        s_shape = 0.7 * s_shape + 0.3
    elif legs <= 1.15:
        s_shape = 0.8 * s_shape
    big = cv2.resize(255 - box.astype(np.uint8) * 255, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    big = cv2.copyMakeBorder(big, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    try:
        t = pytesseract.image_to_string(big, config="--psm 10 --oem 1 -c tessedit_char_whitelist=PA").strip()
    except Exception:
        t = ""
    s_t = 0.85 if t == "A" else 0.15 if t == "P" else 0.5
    p_a = 0.8 * s_shape + 0.2 * s_t
    label = "AB" if p_a >= 0.5 else "P"
    conf = abs(p_a - 0.5) * 2
    reason = "" if conf >= (threshold - 0.5) * 2 else f"Low confidence ({int(conf * 100)}%)"
    return Decision(label, conf, reason)
