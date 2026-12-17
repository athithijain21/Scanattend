"""
Generate realistic phone-photo test images of filled attendance sheets.

Marks are drawn as jittered pen strokes (not a font) so they behave like
handwriting: variable size, slant, stroke width, ink colour, and some
deliberately unclear cases (blank, scribble, overwritten).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

FIRST = ["Neha", "Athithi", "Mohammed", "Saahil", "Aditya", "Bhavya", "Chirag", "Deepika",
         "Esha", "Farhan", "Gagan", "Harshitha", "Ishaan", "Jeevan", "Keerthi", "Lavanya",
         "Manish", "Nidhi", "Omkar", "Pooja", "Rakshith", "Sanjana", "Tejas", "Varun",
         "Yashas", "Zoya", "Akash", "Shreya", "Rohan", "Ananya", "Karthik", "Meghana"]
LAST = ["Devadiga", "Jain", "Affan", "Shetty", "Rao", "Kamath", "Pai", "Bhat", "Hegde",
        "D'Souza", "Nayak", "Poojary", "Kulal", "Salian", "Prabhu", "Acharya"]


def make_roster(n: int, seed: int = 1, prefix: str = "4SO24CB") -> list[dict]:
    rnd = random.Random(seed)
    nums = sorted(rnd.sample(range(1, 70), n))
    out = []
    for i, num in enumerate(nums, 1):
        out.append({"sl_no": i, "name": f"{rnd.choice(FIRST)} {rnd.choice(LAST)}",
                    "usn": f"{prefix}{num:03d}"})
    return out


# ---------------------------------------------------------------- handwriting
def _jit(pts, rnd, amt):
    return [(x + rnd.gauss(0, amt), y + rnd.gauss(0, amt)) for x, y in pts]


def _arc(cx, cy, rx, ry, a0, a1, n=10):
    return [(cx + rx * np.cos(np.radians(a)), cy + ry * np.sin(np.radians(a)))
            for a in np.linspace(a0, a1, n)]


def letter_strokes(ch: str, rnd: random.Random):
    """Strokes in a unit box (x 0..w, y 0..1)."""
    if ch == "P":
        bowl_h = rnd.uniform(0.45, 0.6)
        return [[(0.05, 0.0), (0.05, 1.0)],
                [(0.05, 0.02)] + _arc(0.28, bowl_h / 2, 0.30, bowl_h / 2, -90, 90) + [(0.05, bowl_h)]], 0.6
    if ch == "A":
        return [[(0.0, 1.0), (0.35, 0.0), (0.7, 1.0)], [(0.15, 0.6), (0.55, 0.6)]], 0.75
    if ch == "B":
        return [[(0.05, 0.0), (0.05, 1.0)],
                [(0.05, 0.0)] + _arc(0.25, 0.24, 0.28, 0.24, -90, 90) + [(0.05, 0.48)],
                [(0.05, 0.48)] + _arc(0.28, 0.74, 0.32, 0.26, -90, 90) + [(0.05, 1.0)]], 0.65
    raise ValueError(ch)


def draw_mark(canvas: np.ndarray, box, text: str, rnd: random.Random, color):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    size = bh * rnd.uniform(0.45, 0.75)
    slant = rnd.uniform(-0.25, 0.15)
    thick = max(2, int(size * rnd.uniform(0.07, 0.12)))
    widths = [letter_strokes(c, rnd)[1] for c in text]
    total = sum(widths) * size + (len(text) - 1) * size * 0.15
    cx = x0 + (bw - total) / 2 + rnd.uniform(-0.12, 0.12) * bw
    cy = y0 + (bh - size) / 2 + rnd.uniform(-0.1, 0.1) * bh
    for c in text:
        strokes, w = letter_strokes(c, rnd)
        for s in strokes:
            pts = [(cx + (px + slant * (1 - py)) * size, cy + py * size) for px, py in s]
            pts = _jit(pts, rnd, size * 0.025)
            cv2.polylines(canvas, [np.array(pts, np.int32)], False, color, thick, cv2.LINE_AA)
        cx += w * size + size * 0.15


def draw_scribble(canvas, box, rnd, color):
    x0, y0, x1, y1 = box
    pts = [(rnd.uniform(x0 + 10, x1 - 10), rnd.uniform(y0 + 8, y1 - 8)) for _ in range(14)]
    cv2.polylines(canvas, [np.array(pts, np.int32)], False, color, 4, cv2.LINE_AA)


# ---------------------------------------------------------------- sheet
def render_sheet(roster, marks, seed=0):
    rnd = random.Random(seed)
    W, H = 1654, 2339  # A4 @ 200 dpi
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = ImageFont.truetype(FONT_B, 40)
    f = ImageFont.truetype(FONT, 30)
    f_b = ImageFont.truetype(FONT_B, 30)
    d.text((120, 90), "Attendance Sheet  -  CSBS III Sem  -  Section A", font=f_title, fill="black")
    d.text((120, 150), "Course: Data Structures   Date: 09/12/2026   Hour: 2", font=f, fill="black")
    x = [120, 260, 900, 1260, 1534]
    top, rh = 230, 62
    rows = len(roster) + 1
    for i in range(rows + 1):
        d.line([(x[0], top + i * rh), (x[-1], top + i * rh)], fill="black", width=3)
    for xx in x:
        d.line([(xx, top), (xx, top + rows * rh)], fill="black", width=3)
    for j, hdr in enumerate(["Sl. No", "Name", "USN", "P / AB"]):
        d.text((x[j] + 15, top + 14), hdr, font=f_b, fill="black")
    for i, s in enumerate(roster, 1):
        y = top + i * rh + 14
        d.text((x[0] + 30, y), str(s["sl_no"]), font=f, fill="black")
        d.text((x[1] + 15, y), s["name"], font=f, fill="black")
        d.text((x[2] + 15, y), s["usn"], font=f, fill="black")
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    ink = rnd.choice([(140, 40, 20), (30, 30, 30), (160, 60, 30)])  # blue/black pen (BGR)
    for i, m in enumerate(marks, 1):
        box = (x[3], top + i * rh, x[4], top + (i + 1) * rh)
        if m in ("P", "AB", "A"):
            draw_mark(arr, box, m, rnd, ink)
        elif m == "SCRIBBLE":
            draw_scribble(arr, box, rnd, ink)
        elif m == "OVER":
            draw_mark(arr, box, "AB", rnd, ink)
            draw_mark(arr, box, "P", rnd, ink)
            draw_scribble(arr, box, rnd, ink)
    return arr


def photograph(sheet: np.ndarray, rnd: random.Random, level: int = 1) -> np.ndarray:
    """Simulate a phone photo: desk background, perspective, light, blur, noise."""
    h, w = sheet.shape[:2]
    BW, BH = int(w * 1.35), int(h * 1.25)
    bg = np.full((BH, BW, 3), rnd.choice([(60, 80, 110), (90, 90, 90), (40, 60, 80)]), np.uint8)
    bg = cv2.add(bg, np.random.default_rng(rnd.randint(0, 9999)).integers(0, 25, bg.shape, dtype=np.uint8))
    j = 0.04 * level
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    ox, oy = (BW - w) / 2, (BH - h) / 2
    dst = np.float32([[ox + rnd.uniform(-j, j) * w, oy + rnd.uniform(-j, j) * h],
                      [ox + w + rnd.uniform(-j, j) * w, oy + rnd.uniform(-j, j) * h],
                      [ox + w + rnd.uniform(-j, j) * w, oy + h + rnd.uniform(-j, j) * h],
                      [ox + rnd.uniform(-j, j) * w, oy + h + rnd.uniform(-j, j) * h]])
    M = cv2.getPerspectiveTransform(src, dst)
    paper = cv2.warpPerspective(sheet, M, (BW, BH))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (BW, BH))
    out = np.where(mask[..., None] > 0, paper, bg)
    # rotation
    ang = rnd.uniform(-4, 4) * level
    R = cv2.getRotationMatrix2D((BW / 2, BH / 2), ang, 1.0)
    out = cv2.warpAffine(out, R, (BW, BH), borderMode=cv2.BORDER_REPLICATE)
    # lighting gradient + soft shadow
    yy, xx = np.mgrid[0:BH, 0:BW].astype(np.float32)
    grad = 0.75 + 0.3 * (xx / BW) * rnd.uniform(0.5, 1) + 0.1 * (yy / BH)
    if level >= 2:
        sx = rnd.uniform(0.2, 0.8) * BW
        grad *= 1 - 0.25 * np.exp(-((xx - sx) ** 2) / (2 * (0.12 * BW) ** 2))
    out = np.clip(out.astype(np.float32) * grad[..., None], 0, 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (0, 0), 0.6 + 0.5 * level)
    noise = np.random.default_rng(rnd.randint(0, 9999)).normal(0, 4 * level, out.shape)
    out = np.clip(out + noise, 0, 255).astype(np.uint8)
    # phone resolution + jpeg
    out = cv2.resize(out, (3000 * BW // max(BW, BH), 3000 * BH // max(BW, BH)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def make_case(n_students: int, seed: int, level: int, unclear: int = 2):
    rnd = random.Random(seed)
    roster = make_roster(n_students, seed)
    marks = [("AB" if rnd.random() < 0.25 else "P") for _ in roster]
    for i in rnd.sample(range(n_students), unclear):
        marks[i] = rnd.choice(["", "SCRIBBLE", "OVER"])
    sheet = render_sheet(roster, marks, seed)
    return roster, marks, photograph(sheet, rnd, level)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for k, (n, lvl) in enumerate([(30, 1), (30, 2), (32, 1), (25, 2), (32, 2), (20, 1)]):
        roster, marks, photo = make_case(n, 100 + k, lvl)
        cv2.imwrite(str(out / f"sheet_{k}.jpg"), photo)
        cases.append({"file": f"sheet_{k}.jpg", "roster": roster, "marks": marks, "level": lvl})
    (out / "truth.json").write_text(json.dumps(cases, indent=1))
    print("wrote", len(cases), "cases to", out)
