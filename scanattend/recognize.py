"""
Mark recognition (OCR) module + roster matching.

* USN / roll number: printed text, read with Tesseract, then repaired using
  the VTU USN structure (e.g. 4SO24CB039 = digit, 2 letters, 2 digits,
  2 letters, 3 digits) and matched to the class roster with edit distance.
* Attendance mark: handwritten "P" or "AB". Three independent signals are
  combined into a probability with a confidence score:
      1. shape features (width/height ratio, number of letter blobs)
      2. Tesseract restricted to the letters P / A / B
      3. a k-NN model trained on marks the faculty has already verified
  Blank, scribbled/overwritten or low-confidence marks are flagged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import os
import shutil

import cv2
import numpy as np
import pytesseract

# Windows installs Tesseract outside PATH; allow an override and check the usual place.
_tess = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
if not _tess and os.name == "nt":
    for cand in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                 r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                 # "install for current user only" puts it here:
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Tesseract-OCR", "tesseract.exe"),
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Tesseract-OCR", "tesseract.exe")):
        if os.path.exists(cand):
            _tess = cand
            break
if _tess:
    pytesseract.pytesseract.tesseract_cmd = _tess

# --------------------------------------------------------------------------- #
# USN handling
# --------------------------------------------------------------------------- #
# Positions: D = digit, L = letter.  4 S O 2 4 C B 0 3 9
USN_PATTERN = "DLLDDLLDDD"
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1", "J": "1", "T": "7",
            "Z": "2", "S": "5", "B": "8", "G": "6", "A": "4", "E": "8"}
USN_RE = re.compile(r"^\d[A-Z]{2}\d{2}[A-Z]{2}\d{3}$")


def clean_usn(raw: str, pattern: str = USN_PATTERN) -> str:
    s = re.sub(r"[^A-Za-z0-9]", "", raw or "").upper()
    if len(s) != len(pattern):
        return s
    out = []
    for ch, kind in zip(s, pattern):
        if kind == "D" and not ch.isdigit():
            ch = TO_DIGIT.get(ch, ch)
        elif kind == "L" and ch.isdigit():
            ch = TO_LETTER.get(ch, ch)
        out.append(ch)
    return "".join(out)


def looks_like_usn(s: str) -> bool:
    return bool(USN_RE.match(s))


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def match_usn(candidate: str, roster_usns: list[str], max_dist: int = 2) -> tuple[str | None, int]:
    """Best roster USN for an OCR'd string. Returns (usn, distance) or (None, d)."""
    if not candidate or not roster_usns:
        return None, 99
    scored = sorted((levenshtein(candidate, u), u) for u in roster_usns)
    best_d, best = scored[0]
    second = scored[1][0] if len(scored) > 1 else 99
    if best_d <= max_dist and second > best_d:
        return best, best_d
    return None, best_d


def _prep_text_cell(cell: np.ndarray, variant: int = 0) -> np.ndarray:
    """Trim cell borders, normalise contrast, upscale.

    variant 0: grayscale (Tesseract's LSTM reads anti-aliased gray far better
               than a hard binarisation of a phone photo)
    variant 1: denoised + Otsu binarised, a fallback for very blurry photos
    """
    if cell.ndim == 3:
        cell = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    h, w = cell.shape[:2]
    m, mw = int(0.08 * h), int(0.03 * w)
    cell = cell[m:h - m, mw:w - mw].astype(np.float32)
    lo, hi = np.percentile(cell, 1), np.percentile(cell, 90)
    cell = np.clip((cell - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    f = 150.0 / max(cell.shape[0], 1)
    cell = cv2.resize(cell, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    if variant == 0:
        blur = cv2.GaussianBlur(cell, (0, 0), 2)
        cell = cv2.addWeighted(cell, 1.6, blur, -0.6, 0)
    else:
        cell = cv2.fastNlMeansDenoising(cell, None, 15, 7, 21)
        _, cell = cv2.threshold(cell, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.copyMakeBorder(cell, 25, 25, 25, 25, cv2.BORDER_CONSTANT, value=255)


def read_text(cell: np.ndarray, whitelist: str | None = None, psm: int = 7,
              variant: int = 0) -> tuple[str, float]:
    img = _prep_text_cell(cell, variant)
    cfg = f"--psm {psm} --oem 1"
    if whitelist:
        cfg += f" -c tessedit_char_whitelist={whitelist}"
    d = pytesseract.image_to_data(img, config=cfg, output_type=pytesseract.Output.DICT)
    words = [(t, float(c)) for t, c in zip(d["text"], d["conf"]) if t.strip() and float(c) >= 0]
    if not words:
        return "", 0.0
    text = " ".join(t for t, _ in words)
    conf = float(np.mean([c for _, c in words]))
    return text, conf


USN_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def read_usn(cell: np.ndarray) -> tuple[str, float]:
    raw, conf = read_text(cell, whitelist=USN_CHARS, psm=7)
    usn = clean_usn(raw)
    if looks_like_usn(usn):
        return usn, conf
    # fallback for blurry / low-contrast photos
    raw2, conf2 = read_text(cell, whitelist=USN_CHARS, psm=7, variant=1)
    usn2 = clean_usn(raw2)
    if looks_like_usn(usn2) or len(usn2) > len(usn):
        return usn2, conf2
    return usn, conf


def read_name(cell: np.ndarray) -> str:
    raw, _ = read_text(cell, psm=7)
    return re.sub(r"[^A-Za-z .]", "", raw).strip()


def name_similarity(a: str, b: str) -> float:
    a, b = a.upper().replace(" ", ""), b.upper().replace(" ", "")
    if not a or not b:
        return 0.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


# --------------------------------------------------------------------------- #
# Attendance mark classification
# --------------------------------------------------------------------------- #
@dataclass
class MarkResult:
    label: str | None          # "P", "AB" or None (unclear)
    confidence: float          # 0..1 confidence in label
    p_absent: float            # probability mark is AB
    reasons: list[str] = field(default_factory=list)
    crop: np.ndarray | None = None
    feature: np.ndarray | None = None
    ink: float = 0.0

    @property
    def flagged(self) -> bool:
        return self.label is None or bool(self.reasons)


def _ink_mask(cell: np.ndarray) -> np.ndarray:
    """Binary ink mask (255=ink) with cell borders and specks removed."""
    h, w = cell.shape
    blur = cv2.GaussianBlur(cell, (3, 3), 0)
    # paper level from the brightest part of the cell keeps faint pencil visible
    paper = np.percentile(blur, 90)
    thr = min(paper - 40, cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    ink = (blur < thr).astype(np.uint8) * 255
    hl = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (max(8, int(w * 0.6)), 1)))
    vl = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(8, int(h * 0.85)))))
    # only lines along the cell's edges are borders; a tall stroke in the middle
    # (the stem of a big P) is part of the mark
    edge_v = np.zeros_like(vl)
    mx = max(3, int(0.15 * w))
    edge_v[:, :mx] = vl[:, :mx]
    edge_v[:, w - mx:] = vl[:, w - mx:]
    # along the top/bottom edges even a short horizontal run is a border piece
    hl_short = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (max(8, int(w * 0.2)), 1)))
    edge_h = np.zeros_like(hl)
    my = max(3, int(0.2 * h))
    me = max(2, int(0.1 * h))
    edge_h[:my, :] = hl[:my, :]
    edge_h[h - my:, :] = hl[h - my:, :]
    edge_h[:me, :] |= hl_short[:me, :]
    edge_h[h - me:, :] |= hl_short[h - me:, :]
    ink = cv2.subtract(ink, cv2.bitwise_or(edge_h, edge_v))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    min_area = max(6, int(0.0015 * h * w))
    keep = np.zeros_like(ink)
    for i in range(1, n):
        x, y, bw, bh, a = stats[i]
        touches_edge = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
        if a < min_area:
            continue
        if touches_edge and (bw < 0.15 * w and bh < 0.3 * h):
            continue  # fragments of the grid line at the border
        thin_v = bw <= max(5, 0.05 * w) and bh >= 3 * bw
        thin_h = bh <= max(5, 0.12 * h) and bw >= 3 * bh
        near_lr = x < 0.15 * w or x + bw > 0.85 * w
        near_tb = y < 0.15 * h or y + bh > 0.85 * h
        if (thin_v and near_lr) or (thin_h and near_tb):
            continue  # left-over piece of a ruled line (slightly curved paper)
        keep[lab == i] = 255
    return keep


def mark_feature(ink: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(ink > 0)
    if len(xs) == 0:
        return None
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    side = max(h, w)
    sq = np.zeros((side, side), np.uint8)
    sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = crop
    small = cv2.resize(sq, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    aspect = np.array([w / max(h, 1)], np.float32)
    return np.concatenate([small.ravel(), aspect * 2.0])


def _segments(ink: np.ndarray, h: int) -> int:
    """Number of letter-like groups separated by horizontal gaps."""
    col = (ink > 0).sum(axis=0) > 0
    gap_min = max(2, int(0.06 * h))
    groups, inrun, gap = 0, False, gap_min
    for v in col:
        if v:
            if not inrun and gap >= gap_min:
                groups += 1
            inrun, gap = True, 0
        else:
            inrun = False
            gap += 1
    return groups


class MarkClassifier:
    def __init__(self, threshold: float = 0.80):
        self.threshold = threshold
        self.knn = None
        self.n_samples = 0

    # -- learning from faculty corrections --------------------------------- #
    def fit(self, features: list[np.ndarray], labels: list[str]):
        from sklearn.neighbors import KNeighborsClassifier
        y = np.array([1 if l == "AB" else 0 for l in labels])
        if len(features) < 10 or len(set(y)) < 2:
            self.knn = None
            self.n_samples = len(features)
            return
        self.knn = KNeighborsClassifier(n_neighbors=min(7, len(features)), weights="distance")
        self.knn.fit(np.vstack(features), y)
        self.n_samples = len(features)

    # -- main entry -------------------------------------------------------- #
    def classify(self, cell: np.ndarray) -> MarkResult:
        reasons: list[str] = []
        h, w = cell.shape[:2]
        ink = _ink_mask(cell)
        ink_ratio = float((ink > 0).mean())
        ys, xs = np.where(ink > 0)
        if len(xs) == 0 or ink_ratio < 0.004:
            return MarkResult(None, 0.0, 0.5, ["Blank – no mark found"], ink=ink_ratio)

        bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
        bw_, bh_ = bx1 - bx0 + 1, by1 - by0 + 1
        if bh_ < 0.18 * h and bw_ < 0.18 * w:
            return MarkResult(None, 0.0, 0.5, ["Only a dot / stray mark"], ink=ink_ratio)
        box = ink[by0:by1 + 1, bx0:bx1 + 1]
        density = float((box > 0).mean())
        aspect = bw_ / max(bh_, 1)
        segs = _segments(box, bh_)

        # ---- signal 1: shape. P ≈ 0.45–0.95 wide-to-tall, AB ≈ 1.2–2.2
        s_shape = 1 / (1 + np.exp(-10.0 * (aspect - 1.07)))
        if segs >= 2 and aspect > 1.0:
            s_shape = 0.8 * s_shape + 0.2 * 0.95

        # ---- signal 2: tesseract on the mark
        crop = 255 - box
        crop = cv2.copyMakeBorder(crop, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        f = 80.0 / max(crop.shape[0], 1)
        crop_big = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        try:
            txt = pytesseract.image_to_string(
                crop_big, config="--psm 8 --oem 1 -c tessedit_char_whitelist=PABpab").strip().upper()
        except Exception:
            txt = ""
        if txt in ("AB", "A8", "4B") or ("A" in txt and "B" in txt):
            s_tess = 0.9
        elif txt == "P":
            s_tess = 0.1
        elif txt in ("A", "B", "AA", "BB"):
            s_tess = 0.75
        elif "P" in txt and len(txt) <= 2:
            s_tess = 0.3
        else:
            s_tess = 0.5

        feat = mark_feature(ink)
        # ---- signal 3: learned from verified samples
        if self.knn is not None and feat is not None:
            s_knn = float(self.knn.predict_proba(feat[None])[0][1])
            p_ab = 0.40 * s_shape + 0.20 * s_tess + 0.40 * s_knn
        else:
            p_ab = 0.70 * s_shape + 0.30 * s_tess

        # ---- overwritten / scribbled detection
        if aspect > 2.6:
            reasons.append("Looks overwritten, struck out or scribbled")
        elif density > 0.75 and bh_ > 0.3 * h:
            reasons.append("Cell is mostly filled in – possibly overwritten")
        elif segs >= 4:
            reasons.append("More than two letters – possibly corrected")

        label = "AB" if p_ab >= 0.5 else "P"
        conf = float(max(p_ab, 1 - p_ab))
        # map 0.5..1 → 0..1 so the score reads naturally
        conf = (conf - 0.5) * 2
        if conf < (self.threshold - 0.5) * 2:
            reasons.append(f"Low confidence ({int(conf * 100)}%)")
        return MarkResult(label if not reasons else label, conf, float(p_ab), reasons,
                          crop=cell, feature=feat, ink=ink_ratio)
