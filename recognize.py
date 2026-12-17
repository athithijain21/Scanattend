"""Attendance mark recognition for the numeric/A register format.

This register uses numeric entries (1, 2, 3, ... ) for Present and a red
handwritten A for Absent. For this specific register format, red ink is the
reliable signal: ordinary handwritten digits can be mistaken for A by OCR.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import cv2
import numpy as np


@dataclass
class MarkResult:
    label: str | None                 # "P", "AB", or None
    confidence: float                # 0..1
    p_absent: float                  # 0..1
    reasons: list[str] = field(default_factory=list)
    crop: np.ndarray | None = None
    feature: np.ndarray | None = None
    ink: float = 0.0

    @property
    def flagged(self) -> bool:
        return self.label is None or bool(self.reasons)


def _red_ink_stats(cell: np.ndarray) -> tuple[int, int]:
    """Return (red-pixel count, largest red connected component) in BGR cell."""
    if cell is None or cell.size == 0 or cell.ndim != 3:
        return 0, 0

    hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)

    # OpenCV hue range is 0..179. Include both ends of red's hue wrap-around.
    low1 = np.array([0, 70, 45], dtype=np.uint8)
    high1 = np.array([15, 255, 255], dtype=np.uint8)
    low2 = np.array([165, 70, 45], dtype=np.uint8)
    high2 = np.array([179, 255, 255], dtype=np.uint8)

    mask = cv2.bitwise_or(
        cv2.inRange(hsv, low1, high1),
        cv2.inRange(hsv, low2, high2),
    )

    count = int(cv2.countNonZero(mask))
    if count == 0:
        return 0, 0

    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    largest = 0
    for idx in range(1, n_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        width = int(stats[idx, cv2.CC_STAT_WIDTH])
        height = int(stats[idx, cv2.CC_STAT_HEIGHT])
        # Reject isolated red pixels; a pen stroke has a small connected shape.
        if width >= 2 and height >= 2:
            largest = max(largest, area)

    return count, largest


class MarkClassifier:
    """Classify red A marks as Absent; non-red cells as Present.

    `fit` is kept for compatibility with the existing Flask application.
    This format uses colour-coded A marks, so no ML training is required.
    """

    def __init__(self, threshold: float = 0.80):
        self.threshold = threshold
        self.n_samples = 0

    def fit(self, features: list[np.ndarray], labels: list[str]) -> None:
        # Compatibility hook; this deterministic rule does not train a model.
        self.n_samples = len(features)

    def classify(self, cell: np.ndarray) -> MarkResult:
        if cell is None or cell.size == 0:
            return MarkResult(None, 0.0, 0.5, ["Empty image crop; verify manually"])

        red_count, largest_red_component = _red_ink_stats(cell)

        # The faintest A in the supplied sample still produced >5 red pixels.
        # Require a small connected component to avoid isolated colour noise.
        if red_count >= 5 and largest_red_component >= 5:
            return MarkResult(
                label="AB",
                confidence=1.0,
                p_absent=1.0,
                reasons=[],
                crop=cell,
                ink=red_count / max(cell.shape[0] * cell.shape[1], 1),
            )

        # In this register, the present entry is a number and absence is a red A.
        # The user has confirmed that unmarked cells also count as present.
        return MarkResult(
            label="P",
            confidence=1.0,
            p_absent=0.0,
            reasons=[],
            crop=cell,
            ink=red_count / max(cell.shape[0] * cell.shape[1], 1),
        )
