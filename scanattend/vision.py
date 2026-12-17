"""
Image processing module.

Takes a phone photo / scan of an attendance sheet and returns a clean,
top-down, deskewed image together with the table grid (row and column
boundaries), so that every student's row and mark cell can be located.

Pipeline
    1. Resize to a working resolution
    2. Find the page outline and correct perspective (if visible)
    3. Find the table outline and correct perspective again (tight crop)
    4. Deskew any remaining rotation using the ruled lines
    5. Extract horizontal / vertical rulings with morphology
    6. Project rulings to get row and column boundaries
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

WORK_WIDTH = 1800  # working width in pixels after warping


class GridNotFound(Exception):
    pass


@dataclass
class Grid:
    image: np.ndarray            # BGR top-down table image
    gray: np.ndarray             # enhanced grayscale
    rows: list[tuple[int, int]]  # (y0, y1) per table row, top to bottom
    cols: list[tuple[int, int]]  # (x0, x1) per table column, left to right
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


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _order_quad(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype("float32")
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype="float32")


def _warp_quad(img: np.ndarray, quad: np.ndarray, out_w: int | None = None) -> np.ndarray:
    tl, tr, br, bl = quad
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    if out_w:
        h = int(h * out_w / max(w, 1))
        w = out_w
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    m = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def _find_quad(mask: np.ndarray, min_area_frac: float) -> np.ndarray | None:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    area_img = mask.shape[0] * mask.shape[1]
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(c) < min_area_frac * area_img:
            break
        peri = cv2.arcLength(c, True)
        for eps in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(c, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                return _order_quad(approx)
        # fall back to min-area rectangle of a big blob
        box = cv2.boxPoints(cv2.minAreaRect(c))
        return _order_quad(box)
    return None


def enhance(gray: np.ndarray) -> np.ndarray:
    """Even out lighting (shadows from a phone) and boost contrast."""
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 31)
    norm = cv2.divide(gray, bg, scale=255)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(norm)


def binarize(gray: np.ndarray) -> np.ndarray:
    """Ink = 255, paper = 0."""
    blk = max(15, (min(gray.shape[:2]) // 60) | 1)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, blk, 12)


def line_masks(bw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = bw.shape
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 22), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 45)))
    horiz = cv2.dilate(cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk), np.ones((3, 3), np.uint8))
    vert = cv2.dilate(cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk), np.ones((3, 3), np.uint8))
    return horiz, vert


def blur_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _deskew_angle(horiz: np.ndarray) -> float:
    lines = cv2.HoughLinesP(horiz, 1, np.pi / 720, threshold=200,
                            minLineLength=horiz.shape[1] // 4, maxLineGap=20)
    if lines is None:
        return 0.0
    angs = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(a) < 15:
            angs.append(a)
    return float(np.median(angs)) if angs else 0.0


def _rotate(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def _peaks(profile: np.ndarray, thresh: float, min_gap: int) -> list[int]:
    """Centres of runs where profile > thresh, merging runs closer than min_gap."""
    idx = np.where(profile > thresh)[0]
    if len(idx) == 0:
        return []
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > 1:
            runs.append((start, prev))
            start = i
        prev = i
    runs.append((start, prev))
    centres = [int((a + b) / 2) for a, b in runs]
    merged = [centres[0]]
    for c in centres[1:]:
        if c - merged[-1] < min_gap:
            merged[-1] = (merged[-1] + c) // 2
        else:
            merged.append(c)
    return merged


def _spans(lines: list[int], min_size: int) -> list[tuple[int, int]]:
    out = []
    for a, b in zip(lines, lines[1:]):
        if b - a >= min_size:
            out.append((a, b))
    return out


# --------------------------------------------------------------------------- #
# main entry
# --------------------------------------------------------------------------- #
def load_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read the image. Please upload a JPG or PNG photo.")
    return img


def locate_grid(img: np.ndarray) -> Grid:
    warnings: list[str] = []
    h, w = img.shape[:2]
    scale = WORK_WIDTH / max(w, h) if max(w, h) > WORK_WIDTH else 1.0
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if blur_score(gray0) < 40:
        warnings.append("The photo looks blurry. Hold the phone steady for better accuracy.")

    # ---- 1. page detection (bright paper against darker background)
    blur = cv2.GaussianBlur(gray0, (7, 7), 0)
    _, paper = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    quad = _find_quad(paper, 0.25)
    if quad is not None:
        area = cv2.contourArea(quad.reshape(-1, 1, 2))
        if area < 0.95 * gray0.size:          # page is genuinely inside the frame
            img = _warp_quad(img, quad, out_w=WORK_WIDTH)

    # ---- 2. table detection on the (maybe) warped page
    gray = enhance(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    bw = binarize(gray)
    horiz, vert = line_masks(bw)
    grid_mask = cv2.bitwise_or(horiz, vert)
    tquad = _find_quad(cv2.dilate(grid_mask, np.ones((5, 5), np.uint8)), 0.03)
    if tquad is None:
        raise GridNotFound("Couldn't find the attendance table. Make sure the whole "
                           "table, including its outer border, is inside the photo.")
    pad = 6
    c = tquad.mean(axis=0)
    tquad = tquad + np.sign(tquad - c) * pad
    img = _warp_quad(img, tquad.astype("float32"), out_w=WORK_WIDTH)

    # ---- 3. residual deskew + final masks
    gray = enhance(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    bw = binarize(gray)
    horiz, vert = line_masks(bw)
    ang = _deskew_angle(horiz)
    if abs(ang) > 0.15:
        img = _rotate(img, ang)
        gray = enhance(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        bw = binarize(gray)
        horiz, vert = line_masks(bw)

    H, W = gray.shape
    hprof = horiz.sum(axis=1) / 255.0
    vprof = vert.sum(axis=0) / 255.0
    ys = _peaks(hprof, 0.35 * W, min_gap=max(8, H // 150))
    xs = _peaks(vprof, 0.35 * H, min_gap=max(8, W // 100))
    if len(ys) < 3 or len(xs) < 3:
        # lines that only partially span (e.g. curled paper): relax
        ys = _peaks(hprof, 0.20 * W, min_gap=max(8, H // 150))
        xs = _peaks(vprof, 0.20 * H, min_gap=max(8, W // 100))
    if len(ys) < 3 or len(xs) < 3:
        raise GridNotFound("The table lines are too faint to detect. Try better "
                           "lighting or a sheet with clearly ruled lines.")

    # rows: drop slivers (double rules); typical row height used as reference
    gaps = np.diff(ys)
    med = np.median(gaps)
    rows = _spans(ys, int(0.45 * med))
    cols = _spans(xs, max(15, W // 60))
    return Grid(image=img, gray=gray, rows=rows, cols=cols, warnings=warnings)
