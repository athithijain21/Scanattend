"""
Reader for bound attendance REGISTERS (many date columns, often a two-page
spread, faint ruling, curved pages) such as:

    Sl | USN | NAME | 1 2 3 ... 10 ||  11 12 ... 20

Unlike the single-sheet reader (vision.py) this does not need a clean,
complete grid. It
  1. finds the printed vertical column lines (each fitted as a slanted line,
     so perspective and curvature are tolerated),
  2. works out which gaps are the USN, NAME and date columns,
  3. finds each student row from the handwriting in the USN column,
  4. follows every row across the date columns (tracking the ink, so the row
     can drift up or down on a curved page).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .vision import binarize, blur_score, enhance

WORK = 2400  # long side in pixels


class RegisterNotFound(Exception):
    pass


@dataclass
class VLine:
    p: np.ndarray        # x = p[0]*y + p[1]
    y0: int
    y1: int

    def x(self, y):
        return float(np.polyval(self.p, y))


@dataclass
class Register:
    image: np.ndarray                 # BGR working image
    gray: np.ndarray
    lines: list[VLine]
    usn_gap: int | None               # index i: column between lines[i] and lines[i+1]
    name_gap: int | None
    date_gaps: list[int]              # indexes of date columns, left to right
    page_break: int | None            # position in date_gaps where the right page starts
    rows_y: list[float]               # y of each student row at the USN column
    pitch: float                      # row height
    slopes: tuple[float, float] = (0.0, 0.0)  # dy/dx of rows on left / right page
    cells: list[list[tuple[int, int, int, int]]] = field(default_factory=list)  # [row][date] -> x0,y0,x1,y1
    warnings: list[str] = field(default_factory=list)

    def gap_box(self, gap: int, y: float, half_h: float, pad: int = 3):
        xl = self.lines[gap].x(y)
        xr = self.lines[gap + 1].x(y)
        return (int(xl + pad), int(y - half_h), int(xr - pad), int(y + half_h))

    def crop(self, box, color=False):
        x0, y0, x1, y1 = box
        H, W = self.gray.shape
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        src = self.image if color else self.gray
        return src[y0:y1, x0:x1]


# --------------------------------------------------------------------------- #
def _vertical_lines(bw: np.ndarray) -> list[VLine]:
    H, W = bw.shape
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, H // 30)))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk)
    n, lab, st, _ = cv2.connectedComponentsWithStats(vert, 8)
    frags = []
    for i in range(1, n):
        x, y, w, h, _a = st[i]
        if h < H * 0.06 or w > W * 0.03:
            continue
        ys, xs = np.where(lab[y:y + h, x:x + w] == i)
        frags.append((ys + y, xs + x))
    if not frags:
        return []
    yref = H / 2
    items = []
    for ys, xs in frags:
        p = np.polyfit(ys, xs, 1)
        if abs(p[0]) > 0.15:          # not near-vertical
            continue
        items.append((np.polyval(p, yref), p, ys, xs))
    items.sort(key=lambda t: t[0])
    merged: list[list] = []
    tol = max(8, W * 0.006)
    for xr, p, ys, xs in items:
        if merged and abs(xr - merged[-1][0]) < tol:
            m = merged[-1]
            m[2] = np.concatenate([m[2], ys])
            m[3] = np.concatenate([m[3], xs])
            m[0] = (m[0] + xr) / 2
        else:
            merged.append([xr, p, ys, xs])
    out = []
    for _xr, _p, ys, xs in merged:
        span = ys.max() - ys.min()
        if span < H * 0.18:
            continue
        p = np.polyfit(ys, xs, 1)
        out.append(VLine(p=p, y0=int(ys.min()), y1=int(ys.max())))
    out.sort(key=lambda l: l.x(H / 2))
    return out


def _date_runs(widths: list[float]) -> list[list[int]]:
    """Runs of >= 4 consecutive gaps of similar narrow width."""
    runs, cur = [], []
    for i, w in enumerate(widths):
        if cur and (abs(w - np.median([widths[j] for j in cur])) <= 0.35 * np.median([widths[j] for j in cur])):
            cur.append(i)
        else:
            if len(cur) >= 4:
                runs.append(cur)
            cur = [i]
    if len(cur) >= 4:
        runs.append(cur)
    return runs


def _row_profile(reg_gray: np.ndarray, ink: np.ndarray, lines, gap: int, y_from: int, y_to: int):
    H = ink.shape[0]
    prof = np.zeros(H, np.float32)
    for y in range(max(0, y_from), min(H, y_to)):
        xl = int(lines[gap].x(y)) + 4
        xr = int(lines[gap + 1].x(y)) - 4
        if xr > xl:
            prof[y] = ink[y, xl:xr].mean()
    return cv2.GaussianBlur(prof.reshape(-1, 1), (1, 0), 3).ravel() if False else np.convolve(prof, np.ones(7) / 7, "same")


def _pitch(profile: np.ndarray, lo: int, hi: int) -> float:
    seg = profile[lo:hi] - profile[lo:hi].mean()
    if len(seg) < 60:
        return 30.0
    ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
    ac /= ac[0] + 1e-9
    best, best_v = None, -1
    for k in range(18, min(len(ac) - 1, 160)):
        if ac[k] > ac[k - 1] and ac[k] >= ac[k + 1] and ac[k] > best_v:
            best, best_v = k, ac[k]
            if best_v > 0.2:
                break
    return float(best or 30)


def _peaks(profile, pitch, lo, hi, rel=0.25):
    seg = profile[lo:hi]
    if seg.max() <= 0:
        return []
    thr = rel * np.percentile(seg[seg > 0], 90) if (seg > 0).any() else 0
    out = []
    md = int(0.6 * pitch)
    y = lo
    cand = [i for i in range(lo + 1, hi - 1)
            if profile[i] >= profile[i - 1] and profile[i] >= profile[i + 1] and profile[i] > thr]
    for c in sorted(cand, key=lambda i: -profile[i]):
        if all(abs(c - o) >= md for o in out):
            out.append(c)
    return sorted(out)


def _ink(gray: np.ndarray) -> np.ndarray:
    bw = binarize(gray)
    H, W = bw.shape
    hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, W // 25), 1)))
    vl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, H // 40))))
    ink = cv2.subtract(bw, cv2.dilate(cv2.bitwise_or(hl, vl), np.ones((3, 3), np.uint8)))
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return (ink > 0).astype(np.float32)


def _page_slope(bw: np.ndarray, x0: int, x1: int, y0: int, y1: int) -> float:
    """Tilt (dy/dx) of the printed horizontal rulings inside one page."""
    x0, x1 = max(0, x0), min(bw.shape[1], x1)
    y0, y1 = max(0, y0), min(bw.shape[0], y1)
    if x1 - x0 < 60 or y1 - y0 < 60:
        return 0.0
    roi = bw[y0:y1, x0:x1]
    w = x1 - x0
    segs = cv2.HoughLinesP(roi, 1, np.pi / 1440, threshold=int(w * 0.25),
                           minLineLength=int(w * 0.4), maxLineGap=8)
    if segs is None:
        return 0.0
    sl = [(d - b) / (c - a) for a, b, c, d in np.asarray(segs).reshape(-1, 4)
          if c != a and abs((d - b) / (c - a)) < 0.3]
    return float(np.median(sl)) if sl else 0.0


def locate_register(img: np.ndarray) -> Register:
    warnings = []
    f = WORK / max(img.shape[:2])
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
    gray0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if blur_score(gray0) < 30:
        warnings.append("The photo looks blurry. Hold the phone steady for better accuracy.")
    gray = enhance(gray0)
    bw = binarize(gray)
    H, W = bw.shape
    lines = _vertical_lines(bw)
    if len(lines) < 6:
        raise RegisterNotFound("Couldn't find the register's column lines. Photograph the open "
                               "register from straight above, with the whole page in view.")
    ym = H / 2
    ink = _ink(gray)

    def widths_of(ls):
        xs = [l.x(ym) for l in ls]
        return [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]

    widths = widths_of(lines)
    runs = [r for r in _date_runs(widths) if np.median([widths[i] for i in r]) < 0.09 * W]
    if not runs:
        raise RegisterNotFound("Couldn't find the date columns in the register.")
    med = float(np.median([widths[i] for r in runs for i in r]))
    # 1. stray / doubled lines make splinter gaps: drop the line that creates them
    changed = True
    while changed:
        changed = False
        widths = widths_of(lines)
        for i, w in enumerate(widths):
            if w < 0.4 * med and 0 < i < len(widths) - 1:
                # remove left or right boundary, whichever gives a width closer to normal
                left_w, right_w = widths[i - 1] + w, widths[i + 1] + w
                drop = i if abs(left_w - med) < abs(right_w - med) else i + 1
                lines.pop(drop)
                changed = True
                break
    widths = widths_of(lines)
    runs = [r for r in _date_runs(widths) if np.median([widths[j] for j in r]) < 0.09 * W]
    if not runs:
        raise RegisterNotFound("Couldn't find the date columns in the register.")
    date_gaps = [j for r in runs for j in r][:60]
    page_break = None
    breaks = [k for k in range(1, len(date_gaps)) if date_gaps[k] != date_gaps[k - 1] + 1]
    if breaks:
        page_break = breaks[0]
    first = date_gaps[0]
    name_gap = first - 1 if first - 1 >= 0 else None
    usn_gap = first - 2 if first - 2 >= 0 else None
    # sanity: USN and NAME columns are much wider than a date column
    dw = np.median([widths[i] for i in date_gaps])
    if name_gap is not None and widths[name_gap] < 2.5 * dw:
        name_gap = None
    if usn_gap is not None and (name_gap is None or widths[usn_gap] < 2.0 * dw):
        usn_gap = None

    # vertical range covered by the table
    y_top = int(np.median([l.y0 for l in lines]))
    y_bot = int(np.median([l.y1 for l in lines]))
    y_top = max(0, min(y_top, H - 1))
    y_bot = min(H, max(y_bot, y_top + 50))
    if usn_gap is not None:
        prof = _row_profile(gray, ink, lines, usn_gap, y_top, y_bot)
    else:
        prof = np.zeros(H, np.float32)
        for g in date_gaps[:5]:
            prof += _row_profile(gray, ink, lines, g, y_top, y_bot)
        warnings.append("Couldn't find the USN column; rows were found from the marks.")
    pitch = _pitch(prof, y_top, y_bot)
    rows = _peaks(prof, pitch, y_top, y_bot)
    if len(rows) < 2:
        raise RegisterNotFound("Couldn't find the student rows in the register.")
    # ---- refine date columns with how much handwriting each holds
    ry0, ry1 = int(rows[min(1, len(rows) - 1)] - 0.5 * pitch), int(rows[-1] + 0.5 * pitch)
    fills = [float(_row_profile(gray, ink, lines, g, ry0, ry1)[ry0:ry1].mean()) for g in date_gaps]
    fmed = float(np.median([f for f in fills if f > 0] or [1]))
    n = len(date_gaps)
    if page_break is None and n > 12:
        # gutter between two pages: 1-2 neighbouring near-empty columns near the middle,
        # with filled columns on both sides
        best = None
        for k in range(4, n - 4):
            for size in (1, 2):
                blk = list(range(k, min(n, k + size)))
                if max(fills[j] for j in blk) > 0.55 * fmed:
                    continue
                if not (any(fills[j] > 0.6 * fmed for j in range(0, k)) and
                        any(fills[j] > 0.6 * fmed for j in range(k + size, n))):
                    continue
                narrow = min(widths[date_gaps[j]] for j in blk) < 0.92 * med
                score = abs(k + size / 2 - n / 2) - (3 if narrow else 0) - 0.5 * size
                if best is None or score < best[0]:
                    best = (score, blk)
        if best:
            blk = best[1]
            date_gaps = [g for j, g in enumerate(date_gaps) if j not in blk]
            fills = [f for j, f in enumerate(fills) if j not in blk]
            page_break = blk[0]
    if page_break is not None:
        # empty margin columns at the start of the right page (dates fill left to right)
        while page_break < len(date_gaps) - 1 and fills[page_break] < 0.35 * fmed and \
                any(f > 0.6 * fmed for f in fills[page_break + 1:]):
            date_gaps.pop(page_break)
            fills.pop(page_break)
    ymid = H // 2
    xl0 = int(lines[0].x(ymid))
    if page_break is not None:
        xg0 = int(lines[date_gaps[page_break - 1] + 1].x(ymid))
        xg1 = int(lines[date_gaps[page_break]].x(ymid))
    else:
        xg0 = xg1 = int(lines[date_gaps[-1] + 1].x(ymid))
    xr1 = int(lines[date_gaps[-1] + 1].x(ymid))
    slopes = (_page_slope(bw, xl0, xg0, y_top, y_bot), _page_slope(bw, xg1, xr1, y_top, y_bot))
    return Register(image=img, gray=gray, lines=lines, usn_gap=usn_gap, name_gap=name_gap,
                    date_gaps=date_gaps, page_break=page_break, rows_y=[float(r) for r in rows],
                    pitch=pitch, slopes=slopes, warnings=warnings), ink


class HLine:
    """A printed ruling, followed along its own pixels (pages curl near the
    binding, so no single straight or curved fit is accurate everywhere)."""

    def __init__(self, xs: np.ndarray, ys: np.ndarray):
        order = np.argsort(xs)
        xs, ys = xs[order], ys[order]
        self.p = np.polyfit(xs, ys, 1)
        bins = np.arange(xs.min(), xs.max() + 24, 24)
        bx, by = [], []
        for a, b in zip(bins, bins[1:]):
            m = (xs >= a) & (xs < b)
            if m.sum() >= 4:
                bx.append(float(np.median(xs[m])))
                by.append(float(np.median(ys[m])))
        self.bx, self.by = np.array(bx), np.array(by)

    def y(self, x: float) -> float:
        if len(self.bx) >= 2 and self.bx[0] <= x <= self.bx[-1]:
            return float(np.interp(x, self.bx, self.by))
        # outside the seen part: continue the nearest end with the overall slope
        if len(self.bx):
            if x < self.bx[0]:
                return float(self.by[0] + self.p[0] * (x - self.bx[0]))
            return float(self.by[-1] + self.p[0] * (x - self.bx[-1]))
        return float(np.polyval(self.p, x))


def _hlines(bw: np.ndarray, x0: int, x1: int, y0: int, y1: int) -> list[HLine]:
    """Printed horizontal rulings inside one page."""
    x0, x1 = max(0, x0), min(bw.shape[1], x1)
    y0, y1 = max(0, y0), min(bw.shape[0], y1)
    w = x1 - x0
    if w < 60 or y1 - y0 < 60:
        return []
    roi = bw[y0:y1, x0:x1]
    hor = cv2.morphologyEx(roi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w // 12), 1)))
    hor = cv2.dilate(hor, np.ones((3, 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(hor, 8)
    items = []
    for i in range(1, n):
        x, y, ww, hh, _a = st[i]
        if ww < w * 0.12:
            continue
        ys, xs = np.where(lab[y:y + hh, x:x + ww] == i)
        xs, ys = xs + x, ys + y
        p = np.polyfit(xs, ys, 1)
        if abs(p[0]) > 0.2:
            continue
        items.append([np.polyval(p, w / 2), p, xs, ys])
    items.sort(key=lambda t: t[0])
    merged = []
    for it in items:
        if merged and abs(it[0] - merged[-1][0]) < 8 and abs(it[1][0] - merged[-1][1][0]) < 0.03:
            m = merged[-1]
            m[2] = np.concatenate([m[2], it[2]])
            m[3] = np.concatenate([m[3], it[3]])
            m[1] = np.polyfit(m[2], m[3], 1)
            m[0] = np.polyval(m[1], w / 2)
        else:
            merged.append(it)
    out = []
    for _yc, _p, xs, ys in merged:
        if xs.max() - xs.min() < w * 0.3:
            continue
        out.append(HLine(xs + x0, ys + y0))
    out.sort(key=lambda h: h.y((x0 + x1) / 2))
    return out


def _col_peaks(reg: Register, ink: np.ndarray, g: int, y0: int, y1: int) -> np.ndarray:
    prof = _row_profile(reg.gray, ink, reg.lines, g, y0, y1)
    seg = prof[max(0, y0):y1]
    if not len(seg) or seg.max() <= 0:
        return np.array([])
    return np.array(_peaks(prof, reg.pitch, max(0, y0) + 1, min(len(prof) - 1, y1), rel=0.3), float)


def _best_offset(pred: np.ndarray, peaks: np.ndarray, pitch: float, centre: float = 0.0,
                 reach: float = 0.7) -> float:
    """Shift that best lays the predicted row positions onto the ink rows."""
    if len(peaks) == 0:
        return centre
    best, best_cost = centre, 1e18
    for off in np.arange(centre - reach * pitch, centre + reach * pitch + 1, 1.0):
        d = np.abs((pred + off)[:, None] - peaks[None, :]).min(axis=1)
        cost = np.minimum(d, 0.5 * pitch).sum() + 0.05 * abs(off - centre)
        if cost < best_cost:
            best, best_cost = off, cost
    return float(best)


def track_cells(reg: Register, ink: np.ndarray, shift_rows: int = 0):
    """Locate every row's cell in every date column.

    Preferred: the printed horizontal rulings of each page. A student's row is
    the band between two rulings; the right page's rulings are matched to the
    left page's at the binding. If a page has no usable rulings, fall back to
    following the handwriting (track_cells_by_ink).
    """
    bw = binarize(reg.gray)
    H = reg.gray.shape[0]
    ym = H // 2
    L, dg, pb = reg.lines, reg.date_gaps, reg.page_break
    left_cols = dg[:pb] if pb else dg
    right_cols = dg[pb:] if pb else []
    y0 = int(min(l.y0 for l in L))
    y1 = int(max(l.y1 for l in L))
    xl0, xl1 = int(L[left_cols[0]].x(ym)), int(L[left_cols[-1] + 1].x(ym))
    xs0 = int(L[reg.usn_gap].x(ym)) if reg.usn_gap is not None else xl0
    left = _hlines(bw, xs0, xl1, y0, y1)
    right = []
    if right_cols:
        xr0, xr1 = int(L[right_cols[0]].x(ym)), int(L[right_cols[-1] + 1].x(ym))
        right = _hlines(bw, xr0, xr1, y0, y1)
    if len(left) < len(reg.rows_y) // 2 + 2:
        return track_cells_by_ink(reg, ink)

    def line_y(lines_, i, x):
        """y of ruling i at x; where it wasn't seen, follow its neighbours' shape."""
        h = lines_[i]
        if len(h.bx) >= 2 and h.bx[0] - 10 <= x <= h.bx[-1] + 10:
            return h.y(x)
        x_end = h.bx[-1] if x > h.bx[-1] else h.bx[0]
        deltas = []
        for j in sorted(range(len(lines_)), key=lambda j: abs(j - i)):
            n = lines_[j]
            if j != i and len(n.bx) >= 2 and n.bx[0] - 10 <= min(x, x_end) and max(x, x_end) <= n.bx[-1] + 10:
                deltas.append(n.y(x) - n.y(x_end))
                if len(deltas) >= 4:
                    break
        if deltas:
            return h.y(x_end) + float(np.median(deltas))
        return h.y(x)

    def band_for(lines_, x, y):
        ys_ = [line_y(lines_, i, x) for i in range(len(lines_))]
        for i in range(len(ys_) - 1):
            if ys_[i] <= y < ys_[i + 1] and ys_[i + 1] - ys_[i] < 1.8 * reg.pitch:
                return i
        return None

    # match right-page rulings to left-page rulings at the binding
    rmap = {}
    if right:
        ygl = np.array([line_y(left, i, xl1) for i in range(len(left))])
        ygr = np.array([line_y(right, i, xr0) for i in range(len(right))])
        # the rulings run on across the binding, but a page that isn't lying flat
        # can sit up to about a row higher or lower
        best = (1e18, 0.0)
        for sft in np.arange(-0.5 * reg.pitch, 0.5 * reg.pitch + 1, 1.0):
            d = np.abs(ygl[:, None] + sft - ygr[None, :]).min(axis=1)
            cost = np.minimum(d, 0.5 * reg.pitch).sum() + 0.02 * abs(sft)
            if cost < best[0]:
                best = (cost, sft)
        shift = best[1]
        for i, a in enumerate(ygl):
            j = int(np.argmin([abs(b - (a + shift)) for b in ygr]))
            if abs(ygr[j] - (a + shift)) < 0.4 * reg.pitch:
                rmap[i] = j

    x_usn = (L[reg.usn_gap].x(ym) + L[reg.usn_gap + 1].x(ym)) / 2 if reg.usn_gap is not None else xl0
    reg.shift_rows = shift_rows
    cells = []
    for y in reg.rows_y:
        yy = y
        b = band_for(left, x_usn, y)
        row = []
        for k, g in enumerate(dg):
            on_right = pb is not None and k >= pb
            xc = (L[g].x(ym) + L[g + 1].x(ym)) / 2
            box = None
            if b is not None:
                if not on_right:
                    top, bot = line_y(left, b, xc), line_y(left, b + 1, xc)
                elif b + shift_rows in rmap and b + 1 + shift_rows in rmap:
                    top, bot = (line_y(right, rmap[b + shift_rows], xc),
                                line_y(right, rmap[b + 1 + shift_rows], xc))
                else:
                    top = bot = None
                if top is not None and bot > top:
                    yc, hh = (top + bot) / 2, (bot - top) / 2
                    box = reg.gap_box(g, yc, hh, pad=2)
                    box = (box[0], int(top) + 2, box[2], int(bot) - 1)
            if box is None:  # no ruling: same height as the previous cell
                prev = row[-1] if row else reg.gap_box(g, yy, 0.5 * reg.pitch, pad=2)
                gb = reg.gap_box(g, (prev[1] + prev[3]) / 2, (prev[3] - prev[1]) / 2, pad=2)
                box = gb
            row.append(box)
        cells.append(row)
    # Handwriting is often written a little above or below the printed lines,
    # and can drift within a page. In each date column the marks form one bump
    # per student: below the header, the i-th bump belongs to the i-th student.
    n = len(cells)
    xrm = None
    header = {}
    for k, g in enumerate(dg):
        on_right = pb is not None and k >= pb
        xc = (L[g].x(ym) + L[g + 1].x(ym)) / 2
        if not on_right:
            header[k] = cells[0][k][1] - 0.35 * reg.pitch
        elif right:
            if xrm is None:
                xrm = (xr0 + xr1) / 2
                top_y = float(np.median([L[gg].y0 for gg in right_cols] + [L[gg + 1].y0 for gg in right_cols]))
                r_top = int(np.argmin([abs(line_y(right, i, xrm) - top_y) for i in range(len(right))]))
            header[k] = line_y(right, min(r_top + 2, len(right) - 1), xc) - 0.3 * reg.pitch
        else:
            header[k] = cells[0][k][1] - 0.35 * reg.pitch
    rule_c = np.array([[(cells[i][k][1] + cells[i][k][3]) / 2 for k in range(len(dg))] for i in range(n)])
    final = rule_c.copy()
    for k, g in enumerate(dg):
        first_of_page = k == 0 or (pb is not None and k == pb)
        if first_of_page:
            base = rule_c[:, k].copy()
        else:  # carry on from the previous column, following the rulings' local slope
            base = final[:, k - 1] + (rule_c[:, k] - rule_c[:, k - 1])
        y_from = int(min(header[k], base.min() - 0.6 * reg.pitch))
        y_to = int(base.max() + 1.5 * reg.pitch)
        pk = _col_peaks(reg, ink, g, y_from, y_to)
        pk = np.array([p_ for p_ in pk if p_ > header[k] + 0.15 * reg.pitch])
        best = None
        for j in range(0, max(0, len(pk) - n) + 1):
            cand = pk[j:j + n]
            if len(cand) < n:
                break
            if n > 1:
                gaps_ = np.diff(cand)
                if gaps_.min() < 0.55 * reg.pitch or gaps_.max() > 1.6 * reg.pitch:
                    continue
            sh = float(np.median(cand - base))
            reach = 0.7 if first_of_page else 0.35
            if abs(sh) > reach * reg.pitch:
                continue
            cost = float(np.minimum(np.abs(cand - base - sh), reg.pitch).mean()) + 0.1 * abs(sh)
            if best is None or cost < best[0]:
                best = (cost, cand, sh)
        col = base.copy()
        if best is not None and best[0] < 0.3 * reg.pitch:
            cand, sh = best[1], best[2]
            for i in range(n):
                col[i] = cand[i] if abs(cand[i] - base[i] - sh) < 0.4 * reg.pitch else base[i] + sh
        else:
            # blank-ish column: snap rows individually where a bump is close
            for i in range(n):
                if len(pk):
                    jj = int(np.argmin(np.abs(pk - base[i])))
                    if abs(pk[jj] - base[i]) < 0.3 * reg.pitch:
                        col[i] = pk[jj]
        final[:, k] = col
    for i in range(n):
        for k in range(len(dg)):
            x0, y0, x1, y1 = cells[i][k]
            hh = (y1 - y0) / 2
            cells[i][k] = (x0, int(final[i, k] - hh), x1, int(final[i, k] + hh))
    reg.cells = cells
    return reg


def track_cells_by_ink(reg: Register, ink: np.ndarray):
    """Locate every row's cell in every date column.

    Each date column's handwriting forms bumps along y (one per row). Rows are
    carried from column to column (USN column -> date 1 -> date 2 ...): first the
    whole set is shifted by the offset that best fits that column's bumps (this
    absorbs page tilt and the jump across the binding), then each row snaps to
    its nearest bump.
    """
    half = 0.5 * reg.pitch
    ys = np.array(reg.rows_y, float)
    vel = np.zeros_like(ys)          # each row's own drift per column
    cells = [[None] * len(reg.date_gaps) for _ in ys]
    for k, g in enumerate(reg.date_gaps):
        lo = int(ys.min() - 1.2 * reg.pitch)
        hi = int(ys.max() + 1.2 * reg.pitch)
        peaks = _col_peaks(reg, ink, g, lo, hi)
        jump = k == 0 or (reg.page_break is not None and k == reg.page_break)
        if jump:
            # first column / first column after the binding: one shift for all rows
            pred = ys + _best_offset(ys, peaks, reg.pitch, reach=0.6)
        else:
            pred = ys + vel
        new = pred.copy()
        if len(peaks):
            for i, py in enumerate(pred):
                j = int(np.argmin(np.abs(peaks - py)))
                if abs(peaks[j] - py) < 0.4 * reg.pitch:
                    new[i] = 0.85 * peaks[j] + 0.15 * py
        for i in range(1, len(new)):                 # rows stay ordered
            if new[i] < new[i - 1] + 0.6 * reg.pitch:
                new[i] = pred[i]
        if not jump:
            vel = np.clip(0.5 * vel + 0.5 * (new - ys), -0.25 * reg.pitch, 0.25 * reg.pitch)
        for i, y in enumerate(new):
            cells[i][k] = reg.gap_box(g, y, half * 0.95, pad=2)
        ys = new
    reg.cells = cells
    return reg
