"""
End-to-end processing of a photographed attendance REGISTER page.

photo -> columns + rows (register.py) -> marks for the chosen date column
      (register_marks.py) -> rows matched to the class list in order
      -> ScanResult, the same structure the single-sheet reader returns,
         so the review screen, saving and upload work unchanged.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import register_marks as M
from .pipeline import ScanResult, ScanRow, Student, _data_uri
from .recognize import clean_usn, levenshtein, looks_like_usn, read_usn
from .register import locate_register, track_cells

SCHEME_LABEL = {"pab": "P / AB", "pa": "P / A", "count": "Running count"}


# --------------------------------------------------------------------------- #
# matching rows to the class list
# --------------------------------------------------------------------------- #
def _usn_score(read: str, usn: str) -> float:
    if not read:
        return 0.0
    s = 1 - levenshtein(read, usn) / max(len(usn), 1)
    # the last digits identify the student within a class: weigh them more
    tail_r, tail_u = read[-3:], usn[-3:]
    if tail_r == tail_u:
        s += 0.35
    elif tail_r[-2:] == tail_u[-2:]:
        s += 0.15
    return min(1.0, max(0.0, s))


def align_rows(reads: list[str], roster: list[Student]) -> list[tuple[int | None, float]]:
    """Match register rows to students, keeping both in order (the register
    lists students in roll order). Returns (roster index | None, score) per row.
    Rows may skip students (a page holds only part of the class), never reorder."""
    m, n = len(reads), len(roster)
    S = np.array([[_usn_score(r, s.usn) for s in roster] for r in reads]) if m and n else np.zeros((m, n))
    NEG = -1e9
    skip_row = -0.6          # a register row with no student (e.g. a stray line)
    skip_stu_mid = -0.15     # a student missing from the middle of the page
    # dp[i][j]: best score using rows[:i] and roster[:j]; skipping roster entries
    # before the first and after the last matched row is free
    dp = np.full((m + 1, n + 1), NEG)
    back = np.zeros((m + 1, n + 1), np.int8)
    dp[0, :] = 0.0
    for i in range(1, m + 1):
        for j in range(0, n + 1):
            best, how = dp[i - 1, j] + skip_row, 1
            if j > 0:
                v = dp[i - 1, j - 1] + S[i - 1, j - 1] + 0.2   # a match is worth something on its own
                if v > best:
                    best, how = v, 2
                v = dp[i, j - 1] + (skip_stu_mid if i < m else 0.0)
                if v > best:
                    best, how = v, 3
            dp[i, j] = best
            back[i, j] = how
    i, j = m, int(np.argmax(dp[m]))
    out: list[tuple[int | None, float]] = [(None, 0.0)] * m
    while i > 0:
        how = back[i, j]
        if how == 2:
            out[i - 1] = (j - 1, float(S[i - 1, j - 1]))
            i, j = i - 1, j - 1
        elif how == 1:
            i -= 1
        else:
            j -= 1
    return out


def _confident_matches(match: list[tuple[int | None, float]]) -> list[bool]:
    """A match is trusted if its USN reads well, or if it sits in an unbroken run
    between two well-read rows (so the order alone pins it down)."""
    good = [j is not None and s >= 0.7 for j, s in match]
    ok = list(good)
    anchors = [i for i, g in enumerate(good) if g]
    for a, b in zip(anchors, anchors[1:]):
        ja, jb = match[a][0], match[b][0]
        if b - a == jb - ja and all(match[i][0] is not None for i in range(a, b + 1)):
            for i in range(a + 1, b):
                ok[i] = True
    # rows before the first / after the last anchor, contiguous with it
    if anchors:
        f = anchors[0]
        for i in range(f - 1, max(-1, f - 3), -1):
            if match[i][0] is not None and match[f][0] - match[i][0] == f - i:
                ok[i] = True
        l_ = anchors[-1]
        for i in range(l_ + 1, min(len(match), l_ + 3)):
            if match[i][0] is not None and match[i][0] - match[l_][0] == i - l_:
                ok[i] = True
    return ok


# --------------------------------------------------------------------------- #
def process_register(image: np.ndarray, roster: list[Student], scheme: str = "count",
                     date_col: int | None = None) -> ScanResult:
    reg, ink = locate_register(image)
    warnings = list(reg.warnings)
    pool = ThreadPoolExecutor(max_workers=min(8, (os.cpu_count() or 2) * 2))

    # USNs (handwritten in registers: read what we can, then align by order)
    def read_row_usn(y):
        if reg.usn_gap is None:
            return ""
        return read_usn(reg.crop(reg.gap_box(reg.usn_gap, y, reg.pitch * 0.55, pad=1), color=True))[0]

    reads = list(pool.map(read_row_usn, reg.rows_y))
    # header rows at the top ("USN", "Sl. No." ...) hold no digits
    while reads and not any(ch.isdigit() for ch in reads[0]):
        reads.pop(0)
        reg.rows_y.pop(0)
    if not reg.rows_y:
        raise ValueError("Couldn't find any student rows in the register.")
    track_cells(reg, ink)

    cells = list(pool.map(lambda row: [M.read_cell(M.cell_crop(reg, b)) for b in row], reg.cells))
    n_dates = len(reg.date_gaps)
    filled = [sum(0 if r[k].blank else 1 for r in cells) / max(1, len(cells)) for k in range(n_dates)]
    if date_col is None or not (1 <= date_col <= n_dates):
        used = [k for k, f in enumerate(filled) if f >= 0.5]
        target = used[-1] if used else n_dates - 1
    else:
        target = date_col - 1
    if filled[target] < 0.3:
        warnings.append(f"Date column {target + 1} is mostly empty – is that the right column?")

    red_t = M.red_threshold([c for r in cells for c in r])
    has_a = True
    if scheme == "count":
        if red_t is None:
            # no second ink colour: decide whether the register uses 'A' at all
            sample = [c for r in cells for c in r[: target + 1] if not c.blank][:60]
            a_like = sum(1 for c in sample if M.is_letter_a(c) >= 0.55)
            has_a = a_like >= max(2, 0.04 * len(sample))

    def decide(i):
        row = cells[i]
        if scheme == "count":
            return M.decide_count(row, target, red_t, has_a)
        return M.decide_letters(row[target], scheme)

    decisions = list(pool.map(decide, range(len(cells))))
    pool.shutdown()

    match = align_rows(reads, roster)
    trusted = _confident_matches(match)
    rows: list[ScanRow] = []
    used_ids = set()
    lo_k = max(0, target - 3)
    for i, (dec, (j, score)) in enumerate(zip(decisions, match)):
        st = roster[j] if j is not None else None
        reasons = [dec.reason] if dec.reason else []
        if dec.mark is None and not reasons:
            reasons.append("Unclear mark")
        if dec.confidence < 0.6 and not reasons:
            reasons.append(f"Low confidence ({int(dec.confidence * 100)}%)")
        if st is None:
            reasons.append(f"USN '{reads[i] or '—'}' not matched to the class list")
        elif not trusted[i]:
            reasons.append(f"USN read as '{reads[i] or '—'}'; matched by order – please confirm")
        if st is not None:
            used_ids.add(st.id)
        # what the faculty sees: the target cell, plus the previous few days for a count
        b = reg.cells[i][target]
        if scheme == "count":
            a = reg.cells[i][lo_k]
            x0, x1 = a[0] - 2, b[2] + 2
        else:
            x0, x1 = b[0] - 4, b[2] + 4
        h = b[3] - b[1]
        crop = reg.crop((x0, int(b[1] - 0.25 * h), x1, int(b[3] + 0.25 * h)), color=True).copy()
        if scheme == "count" and target > lo_k:
            # outline today's cell
            ox = b[0] - x0
            cv2.rectangle(crop, (max(0, ox - 1), 1), (crop.shape[1] - 2, crop.shape[0] - 2), (40, 160, 40), 2)
        first, last = reg.cells[i][0], reg.cells[i][-1]
        usn_box = reg.gap_box(reg.usn_gap, reg.rows_y[i], reg.pitch * 0.6) if reg.usn_gap is not None else first
        strip = reg.crop((usn_box[0], int(min(usn_box[1], first[1]) - 0.2 * h), last[2],
                          int(max(usn_box[3], last[3]) + 0.2 * h)), color=True)
        rows.append(ScanRow(
            row_index=i, usn_read=reads[i], usn_conf=score * 100, student=st,
            match_method="usn" if trusted[i] else "order", mark=dec.mark,
            confidence=float(dec.confidence), reasons=reasons,
            mark_img=_data_uri(crop, 360), row_img=_data_uri(strip, 1000, 70), feature=None))

    missing = []   # students of other pages are not "missing" for a register page
    col_txt = f"date column {target + 1}" + (f" (page {'2' if reg.page_break is not None and target >= reg.page_break else '1'})"
                                               if reg.page_break is not None else "")
    warnings.insert(0, f"Read {col_txt} of the register as {SCHEME_LABEL.get(scheme, scheme)} marks.")
    preview = reg.image.copy()
    for r in reg.cells:
        bx = r[target]
        cv2.rectangle(preview, bx[:2], bx[2:], (40, 160, 40), 3)
    return ScanResult(rows=rows, warnings=warnings, missing=missing,
                      columns={"layout": "register", "date_col": target + 1, "n_dates": n_dates,
                               "scheme": scheme, "red_ink": red_t is not None},
                      preview=_data_uri(preview, 1000, 70))
