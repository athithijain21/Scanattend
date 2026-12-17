"""Image processing and table-grid detection for ScanAttend."""
from __future__ import annotations

from dataclasses import dataclass, field
import cv2
import numpy as np

WORK_WIDTH = 1800


class GridNotFound(Exception):
    pass


@dataclass
class Grid:
    image: np.ndarray
    gray: np.ndarray
    rows: list[tuple[int, int]]
    cols: list[tuple[int, int]]
    warnings: list[str] = field(default_factory=list)

    def cell(self, r: int, c: int, inset: float = 0.0, gray: bool = True) -> np.ndarray:
        y0, y1 = self.rows[r]
        x0, x1 = self.cols[c]
        dy = int((y1 - y0) * inset)
        dx = int((x1 - x0) * inset)
        src = self.gray if gray else self.image
        return src[y0 + dy:y1 - dy, x0 + dx:x1 - dx]

    def row_image(self, r: int) -> np.ndarray:
        y0, y1 = self.rows[r]
        return self.image[y0:y1, self.cols[0][0]:self.cols[-1][1]]


def _order_quad(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype("float32")
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype="float32",
    )


def _warp_quad(img: np.ndarray, quad: np.ndarray, out_w: int | None = None) -> np.ndarray:
    tl, tr, br, bl = quad
    width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    if out_w:
        height = int(height * out_w / max(width, 1))
        width = out_w
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(
        img, matrix, (width, height), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _find_quad(mask: np.ndarray, min_area_frac: float) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    image_area = mask.shape[0] * mask.shape[1]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(contour) < min_area_frac * image_area:
            break
        perimeter = cv2.arcLength(contour, True)
        for epsilon in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(contour, epsilon * perimeter, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                return _order_quad(approx)
        box = cv2.boxPoints(cv2.minAreaRect(contour))
        return _order_quad(box)
    return None


def enhance(gray: np.ndarray) -> np.ndarray:
    background = cv2.medianBlur(
        cv2.dilate(gray, np.ones((7, 7), np.uint8)), 31
    )
    normalised = cv2.divide(gray, background, scale=255)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(normalised)


def binarize(gray: np.ndarray) -> np.ndarray:
    block = max(15, (min(gray.shape[:2]) // 60) | 1)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 12
    )


def line_masks(bw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find table rules, including shorter rule segments on both sides of a fold."""
    height, width = bw.shape
    # Match the original line filter; the lower projection thresholds below
    # recover lines interrupted by the centre fold without picking up handwriting.
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(20, width // 22), 1)
    )
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, max(20, height // 45))
    )
    horizontal = cv2.dilate(
        cv2.morphologyEx(bw, cv2.MORPH_OPEN, horizontal_kernel),
        np.ones((3, 3), np.uint8),
    )
    vertical = cv2.dilate(
        cv2.morphologyEx(bw, cv2.MORPH_OPEN, vertical_kernel),
        np.ones((3, 3), np.uint8),
    )
    return horizontal, vertical


def blur_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _deskew_angle(horizontal: np.ndarray) -> float:
    lines = cv2.HoughLinesP(
        horizontal, 1, np.pi / 720, threshold=200,
        minLineLength=horizontal.shape[1] // 4, maxLineGap=20,
    )
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) < 15:
            angles.append(angle)
    return float(np.median(angles)) if angles else 0.0


def _rotate(img: np.ndarray, angle: float) -> np.ndarray:
    height, width = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(
        img, matrix, (width, height), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _peaks(profile: np.ndarray, threshold: float, min_gap: int) -> list[int]:
    indices = np.where(profile > threshold)[0]
    if len(indices) == 0:
        return []
    runs = []
    start = previous = indices[0]
    for value in indices[1:]:
        if value - previous > 1:
            runs.append((start, previous))
            start = value
        previous = value
    runs.append((start, previous))
    centres = [int((a + b) / 2) for a, b in runs]
    merged = [centres[0]]
    for centre in centres[1:]:
        if centre - merged[-1] < min_gap:
            merged[-1] = (merged[-1] + centre) // 2
        else:
            merged.append(centre)
    return merged


def _spans(lines: list[int], min_size: int) -> list[tuple[int, int]]:
    return [(a, b) for a, b in zip(lines, lines[1:]) if b - a >= min_size]


def load_image(data: bytes) -> np.ndarray:
    array = np.frombuffer(data, np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read the image. Upload a JPG or PNG photo.")
    return image


def locate_grid(img: np.ndarray) -> Grid:
    warnings: list[str] = []
    height, width = img.shape[:2]
    scale = WORK_WIDTH / max(width, height) if max(width, height) > WORK_WIDTH else 1.0
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    gray0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if blur_score(gray0) < 40:
        warnings.append("The photo looks blurry. Hold the phone steady for better accuracy.")

    blur = cv2.GaussianBlur(gray0, (7, 7), 0)
    _, paper = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    paper = cv2.morphologyEx(
        paper, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)
    )
    page_quad = _find_quad(paper, 0.25)
    if page_quad is not None:
        area = cv2.contourArea(page_quad.reshape(-1, 1, 2))
        if area < 0.95 * gray0.size:
            img = _warp_quad(img, page_quad, out_w=WORK_WIDTH)

    gray = enhance(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    bw = binarize(gray)
    horizontal, vertical = line_masks(bw)
    grid_mask = cv2.bitwise_or(horizontal, vertical)
    table_quad = _find_quad(
        cv2.dilate(grid_mask, np.ones((5, 5), np.uint8)), 0.03
    )
    if table_quad is None:
        raise GridNotFound(
            "Couldn't find the attendance table. Keep the whole table and its outer border in the photo."
        )

    padding = 6
    centre = table_quad.mean(axis=0)
    table_quad = table_quad + np.sign(table_quad - centre) * padding
    img = _warp_quad(img, table_quad.astype("float32"), out_w=WORK_WIDTH)

    gray = enhance(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    bw = binarize(gray)
    horizontal, vertical = line_masks(bw)
    angle = _deskew_angle(horizontal)
    if abs(angle) > 0.15:
        img = _rotate(img, angle)
        gray = enhance(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        bw = binarize(gray)
        horizontal, vertical = line_masks(bw)

    height, width = gray.shape
    horizontal_profile = horizontal.sum(axis=1) / 255.0
    vertical_profile = vertical.sum(axis=0) / 255.0

    # Lower projection thresholds recover rules that do not span the centre fold.
    ys = _peaks(
        horizontal_profile, 0.15 * width, min_gap=max(8, height // 150)
    )
    xs = _peaks(
        vertical_profile, 0.15 * height, min_gap=max(8, width // 100)
    )

    if len(ys) < 3 or len(xs) < 3:
        ys = _peaks(
            horizontal_profile, 0.10 * width, min_gap=max(8, height // 150)
        )
        xs = _peaks(
            vertical_profile, 0.10 * height, min_gap=max(8, width // 100)
        )

    if len(ys) < 3 or len(xs) < 3:
        raise GridNotFound(
            "The table lines are too faint to detect. Improve lighting and include the full table."
        )

    gaps = np.diff(ys)
    median_gap = np.median(gaps)
    rows = _spans(ys, int(0.45 * median_gap))
    cols = _spans(xs, max(15, width // 60))

    return Grid(image=img, gray=gray, rows=rows, cols=cols, warnings=warnings)
