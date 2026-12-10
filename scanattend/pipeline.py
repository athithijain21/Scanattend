"""
End-to-end processing of one attendance sheet photo.

photo  ->  grid  ->  identify columns  ->  per row: USN + mark  ->  match roster
       ->  list of ScanRow (auto-accepted or flagged for the faculty)
"""
from __future__ import annotations

import base64
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from .recognize import (MarkClassifier, MarkResult, looks_like_usn, match_usn, name_similarity,
                        read_name, read_usn)
from .vision import Grid, locate_grid


@dataclass
class Student:
    id: int
    sl_no: int
    name: str
    usn: str


@dataclass
class ScanRow:
    row_index: int
    usn_read: str
    usn_conf: float
    student: Student | None
    match_method: str            # usn-exact / usn-fuzzy / name / order / none
    mark: str | None             # P / AB / None
    confidence: float
    reasons: list[str] = field(default_factory=list)
    mark_img: str = ""           # data URI of the cropped mark cell
    row_img: str = ""            # data URI of the whole row
    feature: list[float] | None = None

    @property
    def flagged(self) -> bool:
        return bool(self.reasons) or self.mark is None or self.student is None

    def to_dict(self):
        return {
            "row_index": self.row_index, "usn_read": self.usn_read,
            "usn_conf": round(self.usn_conf, 1),
            "student_id": self.student.id if self.student else None,
            "usn": self.student.usn if self.student else self.usn_read,
            "name": self.student.name if self.student else "",
            "sl_no": self.student.sl_no if self.student else None,
            "match_method": self.match_method, "mark": self.mark,
            "confidence": round(self.confidence, 3), "reasons": self.reasons,
            "flagged": self.flagged, "mark_img": self.mark_img, "row_img": self.row_img,
            "feature": self.feature,
        }


@dataclass
class ScanResult:
    rows: list[ScanRow]
    warnings: list[str]
    missing: list[Student]       # roster students not found on the sheet
    columns: dict
    preview: str                 # data URI of the straightened table

    def to_dict(self):
        return {"rows": [r.to_dict() for r in self.rows], "warnings": self.warnings,
                "missing": [s.__dict__ for s in self.missing], "columns": self.columns,
                "preview": self.preview}


def _data_uri(img: np.ndarray, max_w: int = 900, q: int = 80) -> str:
    if img is None or img.size == 0:
        return ""
    if img.shape[1] > max_w:
        f = max_w / img.shape[1]
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else ""


def _column_has_ink(grid: Grid, c: int, rows: list[int]) -> float:
    hits = 0
    for r in rows:
        cell = grid.cell(r, c, inset=0.15)
        if cell.size and (cell < 110).mean() > 0.01:
            hits += 1
    return hits / max(len(rows), 1)


def identify_columns(grid: Grid, mark_col: int | None = None) -> dict:
    """Find which column holds the USN and which holds the attendance mark."""
    n_rows, n_cols = len(grid.rows), len(grid.cols)
    sample = list(range(min(n_rows, 8)))
    usn_scores = []
    for c in range(n_cols):
        hits = 0
        for r in sample:
            s, _ = read_usn(grid.cell(r, c, gray=False))
            if looks_like_usn(s):
                hits += 1
        usn_scores.append(hits)
    usn_col = int(np.argmax(usn_scores)) if max(usn_scores) > 0 else None
    if usn_col is None:
        # second pass over more rows before giving up
        sample = list(range(n_rows))
        usn_scores = [sum(looks_like_usn(read_usn(grid.cell(r, c, gray=False))[0])
                          for r in sample[::2]) for c in range(n_cols)]
        usn_col = int(np.argmax(usn_scores)) if max(usn_scores) > 0 else None

    name_col = None
    if usn_col is not None and usn_col > 0:
        widths = [grid.cols[c][1] - grid.cols[c][0] for c in range(usn_col)]
        name_col = int(np.argmax(widths))

    if mark_col is None or not (0 <= mark_col < n_cols):
        start = (usn_col + 1) if usn_col is not None else n_cols - 1
        candidates = list(range(start, n_cols)) or [n_cols - 1]
        all_rows = list(range(n_rows))
        filled = [(c, _column_has_ink(grid, c, all_rows)) for c in candidates]
        # rightmost column that is filled for most students (latest date on a
        # multi-date sheet); otherwise the first column after the USN
        good = [c for c, f in filled if f >= 0.5]
        mark_col = good[-1] if good else candidates[0]
    return {"usn": usn_col, "name": name_col, "mark": mark_col, "n_cols": n_cols,
            "n_rows": n_rows}


def process_sheet(image: np.ndarray, roster: list[Student], classifier: MarkClassifier,
                  mark_col: int | None = None, scheme: str = "pab") -> ScanResult:
    grid = locate_grid(image)
    cols = identify_columns(grid, mark_col)
    warnings = list(grid.warnings)
    if cols["usn"] is None:
        warnings.append("Couldn't read any USNs; rows were matched to the roster by order. "
                        "Please check every row.")

    roster_usns = [s.usn for s in roster]
    by_usn = {s.usn: s for s in roster}
    rows: list[ScanRow] = []

    # --- pass 1: read every row (Tesseract runs as a subprocess, so threads help)
    def read_row(r: int):
        usn_read, usn_conf = ("", 0.0)
        if cols["usn"] is not None:
            usn_read, usn_conf = read_usn(grid.cell(r, cols["usn"], gray=False))
        mark_cell = grid.cell(r, cols["mark"], inset=0.06)
        if not mark_cell.size:
            return r, usn_read, usn_conf, None
        if scheme == "pa":
            from .register_marks import decide_pa
            d = decide_pa(mark_cell, classifier.threshold)
            mr = MarkResult(d.mark, d.confidence, 1.0 if d.mark == "AB" else 0.0,
                            [d.reason] if d.reason else [], feature=None)
        else:
            mr = classifier.classify(mark_cell)
        return r, usn_read, usn_conf, mr

    with ThreadPoolExecutor(max_workers=min(8, (os.cpu_count() or 2) * 2)) as ex:
        results = list(ex.map(read_row, range(len(grid.rows))))

    for r, usn_read, usn_conf, mr in results:
        if mr is None:
            continue
        fuzzy, _ = match_usn(usn_read, roster_usns)
        # header row: first ruled row, its USN cell holds a title, not a USN
        if r == 0 and not looks_like_usn(usn_read) and not fuzzy:
            continue
        student, method = None, "none"
        if usn_read in by_usn:
            student, method = by_usn[usn_read], "usn-exact"
        elif fuzzy:
            student, method = by_usn[fuzzy], "usn-fuzzy"
        reasons = list(mr.reasons)
        if mr.label is None and not reasons:
            reasons.append("Unclear mark")
        x0, x1 = grid.cols[cols["mark"]]
        y0, y1 = grid.rows[r]
        pad = 4
        mark_img = grid.image[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
        rows.append(ScanRow(
            row_index=r, usn_read=usn_read, usn_conf=usn_conf, student=student,
            match_method=method, mark=mr.label, confidence=mr.confidence, reasons=reasons,
            mark_img=_data_uri(mark_img, 300), row_img=_data_uri(grid.row_image(r), 900, 70),
            feature=mr.feature.round(3).tolist() if mr.feature is not None else None))

    # drop empty trailing rows (blank lines at the bottom of the sheet)
    while rows and rows[-1].student is None and not looks_like_usn(rows[-1].usn_read) \
            and rows[-1].mark is None:
        rows.pop()

    # --- pass 2: duplicates (two rows matched to the same student)
    seen: dict[int, ScanRow] = {}
    for row in rows:
        if row.student is None:
            continue
        if row.student.id in seen:
            other = seen[row.student.id]
            loser = row if row.usn_conf < other.usn_conf else other
            loser.reasons.append(f"USN read twice ({loser.student.usn}); please confirm")
            loser.student, loser.match_method = None, "none"
            if loser is other:
                seen[row.student.id] = row
        else:
            seen[row.student.id] = row
    used = set(seen)

    # --- pass 3: rows with no USN match → try name, then printed order
    remaining = [s for s in roster if s.id not in used]
    for i, row in enumerate(rows):
        if row.student is not None or not remaining:
            continue
        cand = None
        if cols["name"] is not None:
            nm = read_name(grid.cell(row.row_index, cols["name"], gray=False))
            best = max(remaining, key=lambda s: name_similarity(nm, s.name))
            if name_similarity(nm, best.name) >= 0.7:
                cand, method = best, "name"
        if cand is None:
            # neighbour-order: if previous row matched roster position k, try k+1
            prev = next((rows[j].student for j in range(i - 1, -1, -1) if rows[j].student), None)
            nxt_pos = (roster.index(prev) + 1) if prev in roster else i
            if 0 <= nxt_pos < len(roster) and roster[nxt_pos].id not in used:
                cand, method = roster[nxt_pos], "order"
        if cand is not None:
            row.student, row.match_method = cand, method
            used.add(cand.id)
            remaining = [s for s in remaining if s.id != cand.id]
            row.reasons.append(f"USN unclear (read '{row.usn_read or '—'}'); "
                               f"matched by {method} – please confirm")
        else:
            row.reasons.append(f"USN '{row.usn_read or '—'}' not in class list")

    missing = [s for s in roster if s.id not in used]
    if missing:
        warnings.append(f"{len(missing)} student(s) on the class list were not found on the sheet.")
    return ScanResult(rows=rows, warnings=warnings, missing=missing, columns=cols,
                      preview=_data_uri(grid.image, 1000, 70))
