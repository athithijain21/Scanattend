"""Scan one selected date column from the user's 20-column attendance register.

Expected register layout after grid detection:
  grid columns 0..1: USN and student name
  grid column 2..11: register date columns 1..10
  grid columns 12..13: centre fold/gutter
  grid columns 14..23: register date columns 11..20

The two header bands are followed by one grid row per student. Students are
matched by row order because the supplied register uses handwritten USNs and
OCR on those handwritten USNs was unreliable. The roster MUST be in the same
order as the photographed register.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field

import cv2
import numpy as np

from .recognize import MarkClassifier
from .vision import Grid, GridNotFound, locate_grid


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
    match_method: str
    mark: str | None
    confidence: float
    reasons: list[str] = field(default_factory=list)
    mark_img: str = ""
    row_img: str = ""
    feature: list[float] | None = None

    @property
    def flagged(self) -> bool:
        return bool(self.reasons) or self.mark is None or self.student is None

    def to_dict(self) -> dict:
        return {
            "row_index": self.row_index,
            "usn_read": self.usn_read,
            "usn_conf": round(self.usn_conf, 1),
            "student_id": self.student.id if self.student else None,
            "usn": self.student.usn if self.student else self.usn_read,
            "name": self.student.name if self.student else "",
            "sl_no": self.student.sl_no if self.student else None,
            "match_method": self.match_method,
            "mark": self.mark,
            "confidence": round(self.confidence, 3),
            "reasons": self.reasons,
            "flagged": self.flagged,
            "mark_img": self.mark_img,
            "row_img": self.row_img,
            "feature": self.feature,
        }


@dataclass
class ScanResult:
    rows: list[ScanRow]
    warnings: list[str]
    missing: list[Student]
    columns: dict
    preview: str

    def to_dict(self) -> dict:
        return {
            "rows": [row.to_dict() for row in self.rows],
            "warnings": self.warnings,
            "missing": [student.__dict__ for student in self.missing],
            "columns": self.columns,
            "preview": self.preview,
        }


def _data_uri(img: np.ndarray, max_w: int = 900, quality: int = 80) -> str:
    if img is None or img.size == 0:
        return ""
    if img.shape[1] > max_w:
        scale = max_w / img.shape[1]
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(
        ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def _register_grid_column(register_column: int, grid: Grid) -> int:
    """Map visible register column number 1..20 to the detected grid column.

    The photographed register has a central fold that creates two extra grid
    spans between printed columns 10 and 11.
    """
    if not 1 <= register_column <= 20:
        raise ValueError("Choose a register date column from 1 to 20 in Advanced settings.")

    if register_column <= 10:
        grid_col = register_column + 1       # register col 1 -> grid col 2
    else:
        grid_col = register_column + 3       # register col 11 -> grid col 14

    if grid_col >= len(grid.cols):
        raise GridNotFound(
            "The detected table does not contain the expected 20 date columns. "
            "Retake the photo with the full register table visible."
        )
    return grid_col


def process_sheet(
    image: np.ndarray,
    roster: list[Student],
    classifier: MarkClassifier,
    mark_col: int | None = None,
) -> ScanResult:
    """Process one chosen register date column.

    `mark_col` is the register's printed date-column number (1..20), selected
    in Scan sheet > Advanced. It is not the grid's internal column index.
    """
    if not roster:
        raise ValueError("The class roster is empty. Add students before scanning.")

    grid = locate_grid(image)

    if mark_col is None:
        raise ValueError(
            "Choose the matching date column in Scan sheet > Advanced. "
            "For the 02/09 date shown under printed column 2, select Register column 2."
        )

    register_column = int(mark_col)
    grid_col = _register_grid_column(register_column, grid)

    # This photographed register has two header bands and then one row/student.
    expected_grid_rows = len(roster) + 2
    if len(grid.rows) != expected_grid_rows:
        detected_students = max(0, len(grid.rows) - 2)
        raise GridNotFound(
            f"I detected {detected_students} student rows, but the class list has "
            f"{len(roster)} students. The scan is not aligned, so I stopped instead "
            "of guessing attendance. Retake a straight, well-lit photo showing the "
            "entire table, or check that the roster has the same 31 students in the "
            "same order as the register."
        )

    header_rows = 2
    data_grid_rows = grid.rows[header_rows:header_rows + len(roster)]

    if len(data_grid_rows) != len(roster):
        raise GridNotFound("The detected student rows do not match the class roster.")

    warnings = list(grid.warnings)
    warnings.append(
        "Students are matched by row order. The uploaded roster must follow the "
        "same order as the photographed register."
    )

    rows: list[ScanRow] = []

    for index, (student, (y0, y1)) in enumerate(zip(roster, data_grid_rows)):
        # Use original BGR colour: the A marks in this register are red.
        cell = grid.cell(
            header_rows + index,
            grid_col,
            inset=0.15,
            gray=False,
        )

        mark_result = classifier.classify(cell)

        # Keep the selected mark crop and its containing row for faculty review.
        x0, x1 = grid.cols[grid_col]
        pad = 3
        mark_crop = grid.image[
            max(0, y0 - pad):min(grid.image.shape[0], y1 + pad),
            max(0, x0 - pad):min(grid.image.shape[1], x1 + pad),
        ]
        row_crop = grid.image[
            max(0, y0 - pad):min(grid.image.shape[0], y1 + pad),
            grid.cols[0][0]:grid.cols[-1][1],
        ]

        rows.append(
            ScanRow(
                row_index=index,
                usn_read=student.usn,
                usn_conf=100.0,
                student=student,
                match_method="row-order",
                mark=mark_result.label,
                confidence=mark_result.confidence,
                reasons=list(mark_result.reasons),
                mark_img=_data_uri(mark_crop, 300),
                row_img=_data_uri(row_crop, 900, 75),
                feature=None,
            )
        )

    # An exact row count and row-order mapping mean no roster entries are missing.
    return ScanResult(
        rows=rows,
        warnings=warnings,
        missing=[],
        columns={
            "mark": grid_col,
            "register_column": register_column,
            "n_cols": len(grid.cols),
            "n_rows": len(grid.rows),
            "header_rows": header_rows,
        },
        preview=_data_uri(grid.image, 1100, 75),
    )
