"""Printable attendance sheet (PDF) laid out for reliable scanning, plus roster import."""
from __future__ import annotations

import csv
import io
import re

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

ROWS_PER_PAGE = 32


def attendance_pdf(klass, students, date_str: str = "", period: str = "") -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    W, H = A4
    left, right = 18 * mm, W - 18 * mm
    cols = [left, left + 16 * mm, left + 92 * mm, left + 132 * mm, right]
    row_h = 7.4 * mm
    pages = [students[i:i + ROWS_PER_PAGE] for i in range(0, len(students), ROWS_PER_PAGE)] or [[]]
    for pno, chunk in enumerate(pages, 1):
        c.setFont("Helvetica-Bold", 14)
        c.drawString(left, H - 20 * mm, f"Attendance Sheet  -  {klass['name']}")
        c.setFont("Helvetica", 10)
        c.drawString(left, H - 27 * mm,
                     f"Course: {klass['course_code']} {klass['course_name']}    "
                     f"Date: {date_str or '____________'}    Hour: {period or '____'}")
        c.drawRightString(right, H - 27 * mm, f"Page {pno}/{len(pages)}")
        c.setFont("Helvetica-Oblique", 8)
        c.drawString(left, H - 32 * mm, "Write P for Present and AB for Absent inside the box. "
                                        "Strike out and re-write clearly if you make a mistake.")
        top = H - 36 * mm
        n = len(chunk) + 1
        c.setLineWidth(1.4)
        for i in range(n + 1):
            y = top - i * row_h
            c.line(cols[0], y, cols[-1], y)
        for xx in cols:
            c.line(xx, top, xx, top - n * row_h)
        c.setFont("Helvetica-Bold", 10)
        for xx, hdr in zip(cols, ["Sl. No", "Name", "USN", "P / AB"]):
            c.drawString(xx + 2.5 * mm, top - row_h + 2.4 * mm, hdr)
        c.setFont("Helvetica", 10.5)
        for i, s in enumerate(chunk, 1):
            y = top - (i + 1) * row_h + 2.4 * mm
            c.drawString(cols[0] + 4 * mm, y, str(s["sl_no"]))
            c.drawString(cols[1] + 2.5 * mm, y, s["name"][:38])
            c.setFont("Courier-Bold", 11.5)
            c.drawString(cols[2] + 2.5 * mm, y, s["usn"])
            c.setFont("Helvetica", 10.5)
        c.setFont("Helvetica", 9)
        c.drawString(left, top - n * row_h - 10 * mm, "Faculty signature: ______________________")
        c.drawRightString(right, top - n * row_h - 10 * mm, "Scan with ScanAttend")
        c.showPage()
    c.save()
    return buf.getvalue()


USN_HDR = re.compile(r"usn|roll|reg", re.I)
NAME_HDR = re.compile(r"name", re.I)
SL_HDR = re.compile(r"sl|s\.?no|serial|#", re.I)


def parse_roster(filename: str, data: bytes) -> list[dict]:
    """Read Sl No / Name / USN from CSV or Excel. Header names are flexible."""
    rows: list[list[str]]
    if filename.lower().endswith((".xlsx", ".xlsm")):
        from openpyxl import load_workbook
        wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        ws = wb.active
        rows = [[("" if v is None else str(v)).strip() for v in r] for r in ws.iter_rows(values_only=True)]
    else:
        text = data.decode("utf-8-sig", errors="replace")
        rows = [[c.strip() for c in r] for r in csv.reader(io.StringIO(text))]
    rows = [r for r in rows if any(r)]
    if not rows:
        raise ValueError("The file is empty.")
    hdr_idx = next((i for i, r in enumerate(rows[:10]) if any(USN_HDR.search(c) for c in r)), None)
    if hdr_idx is None:
        raise ValueError("Couldn't find a 'USN' column header in the file.")
    hdr = rows[hdr_idx]
    ui = next(i for i, c in enumerate(hdr) if USN_HDR.search(c))
    ni = next((i for i, c in enumerate(hdr) if NAME_HDR.search(c)), None)
    si = next((i for i, c in enumerate(hdr) if SL_HDR.search(c) and i not in (ui, ni)), None)
    out, seen = [], set()
    for r in rows[hdr_idx + 1:]:
        if ui >= len(r) or not r[ui]:
            continue
        usn = re.sub(r"\s", "", r[ui]).upper()
        if usn in seen:
            continue
        seen.add(usn)
        name = r[ni] if ni is not None and ni < len(r) else ""
        try:
            sl = int(float(r[si])) if si is not None and si < len(r) and r[si] else len(out) + 1
        except ValueError:
            sl = len(out) + 1
        out.append({"sl_no": sl, "name": name, "usn": usn})
    if not out:
        raise ValueError("No students found under the USN column.")
    return out


def parse_roster_text(text: str) -> list[dict]:
    """Paste format, one student per line: 'USN, Name' or 'Sl, Name, USN'."""
    out = []
    for line in text.splitlines():
        parts = [p.strip() for p in re.split(r"[,\t;]", line) if p.strip()]
        if not parts:
            continue
        usn = next((p for p in parts if re.fullmatch(r"\d[A-Za-z]{2}\d{2}[A-Za-z]{2,3}\d{3}", p)), None)
        if not usn:
            continue
        name = " ".join(p for p in parts if p != usn and not p.isdigit())
        out.append({"sl_no": len(out) + 1, "name": name, "usn": usn.upper()})
    return out
