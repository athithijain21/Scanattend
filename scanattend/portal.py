"""
Upload / export module.

Contineo (the continuous-evaluation portal) does not publish an open API, so
ScanAttend supports three ways to get verified attendance into it:

  mode = "api"     POST the verified attendance as JSON to an endpoint that
                   the institution's Contineo admin / IT team exposes
                   (URL, token and field names are configurable).
  mode = "mock"    POST to the built-in demo Contineo server (/mock-contineo)
                   so the full flow can be demonstrated without real access.
  mode = "export"  no direct upload; the faculty downloads an Excel / CSV file
                   in the portal's bulk-import layout and uploads it there.

Excel / CSV export is always available regardless of mode.
"""
from __future__ import annotations

import csv
import io
import os
from dataclasses import dataclass

import requests
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


@dataclass
class PortalConfig:
    mode: str = os.environ.get("CONTINEO_MODE", "mock")
    base_url: str = os.environ.get("CONTINEO_BASE_URL", "")
    api_path: str = os.environ.get("CONTINEO_ATTENDANCE_PATH", "/api/attendance")
    token: str = os.environ.get("CONTINEO_API_TOKEN", "")
    present_code: str = os.environ.get("CONTINEO_PRESENT_CODE", "P")
    absent_code: str = os.environ.get("CONTINEO_ABSENT_CODE", "A")
    timeout: int = int(os.environ.get("CONTINEO_TIMEOUT", "20"))

    @property
    def label(self) -> str:
        return {"api": "Contineo (live API)", "mock": "Contineo (demo server)",
                "export": "Excel / CSV export"}.get(self.mode, self.mode)


EXPORT_HEADERS = ["Sl No", "USN", "Student Name", "Course Code", "Course Name", "Class",
                  "Date", "Period", "Attendance"]


def build_rows(session, klass, records, cfg: PortalConfig) -> list[list]:
    out = []
    for r in records:
        out.append([r["sl_no"], r["usn"], r["name"], klass["course_code"], klass["course_name"],
                    klass["name"], session["date"], session["period"],
                    cfg.present_code if r["status"] == "P" else cfg.absent_code])
    return out


def build_payload(session, klass, records, cfg: PortalConfig, faculty) -> dict:
    return {
        "source": "ScanAttend",
        "faculty": {"name": faculty["name"], "email": faculty["email"],
                    "portal_user": faculty["portal_user"]},
        "course": {"code": klass["course_code"], "name": klass["course_name"],
                   "section": klass["name"], "portal_course_id": klass["portal_course_id"]},
        "date": session["date"],
        "period": session["period"],
        "summary": {"total": len(records),
                    "present": sum(r["status"] == "P" for r in records),
                    "absent": sum(r["status"] == "AB" for r in records)},
        "attendance": [{"usn": r["usn"], "name": r["name"],
                        "status": cfg.present_code if r["status"] == "P" else cfg.absent_code}
                       for r in records],
    }


class UploadError(Exception):
    pass


def upload(payload: dict, cfg: PortalConfig, mock_post=None) -> tuple[str, str]:
    """Send attendance to the portal. Returns (reference_id, message).

    mock_post: callable(payload) -> (status_code, json) used in mock mode so the
    demo server is called in-process (no network, no certificate issues).
    """
    if cfg.mode == "export":
        raise UploadError("Direct upload is switched off (CONTINEO_MODE=export). "
                          "Download the Excel file and import it on Contineo.")
    if cfg.mode == "mock":
        code, data = mock_post(payload)
        if code >= 400:
            raise UploadError(f"Demo portal rejected the upload: {data}")
        return str(data.get("reference", "")), data.get("message", "Uploaded")
    if not cfg.base_url:
        raise UploadError("CONTINEO_BASE_URL is not configured.")
    url = cfg.base_url.rstrip("/") + cfg.api_path
    headers = {"Content-Type": "application/json"}
    if cfg.token:
        headers["Authorization"] = f"Bearer {cfg.token}"
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=cfg.timeout)
    except requests.RequestException as e:
        raise UploadError(f"Could not reach the portal: {e}") from e
    if resp.status_code >= 400:
        raise UploadError(f"Portal rejected the upload (HTTP {resp.status_code}): {resp.text[:300]}")
    try:
        data = resp.json()
    except ValueError:
        data = {}
    ref = str(data.get("reference") or data.get("id") or data.get("ref") or "")
    return ref, data.get("message", "Uploaded successfully")


# --------------------------------------------------------------------------- #
# file exports
# --------------------------------------------------------------------------- #
def to_csv(rows: list[list]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(EXPORT_HEADERS)
    w.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def _style_header(ws, ncols):
    fill = PatternFill("solid", fgColor="1F3A5F")
    for c in range(1, ncols + 1):
        cell = ws.cell(row=1, column=c)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.freeze_panes = "A2"


def to_xlsx(rows: list[list], title: str = "Attendance") -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = title[:31]
    ws.append(EXPORT_HEADERS)
    for r in rows:
        ws.append(r)
    _style_header(ws, len(EXPORT_HEADERS))
    widths = [7, 14, 28, 12, 24, 18, 12, 8, 12]
    for i, wdt in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = wdt
    absent_fill = PatternFill("solid", fgColor="FDE2E1")
    for row in ws.iter_rows(min_row=2):
        row[-1].alignment = Alignment(horizontal="center")
        if row[-1].value not in ("P",):
            row[-1].fill = absent_fill
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def report_xlsx(klass, students, sessions, matrix, min_pct: float) -> bytes:
    """Class attendance register: students × sessions with percentage."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Register"
    headers = ["Sl No", "USN", "Name"] + [f"{s['date']} P{s['period']}" for s in sessions] + \
              ["Attended", "Held", "%"]
    ws.append(headers)
    low = PatternFill("solid", fgColor="FDE2E1")
    for st in students:
        marks = [matrix.get((st["id"], s["id"]), "") for s in sessions]
        held = sum(1 for m in marks if m)
        att = sum(1 for m in marks if m == "P")
        pct = round(100 * att / held, 1) if held else ""
        ws.append([st["sl_no"], st["usn"], st["name"]] + marks + [att, held, pct])
        if pct != "" and pct < min_pct:
            for cell in ws[ws.max_row]:
                cell.fill = low
    _style_header(ws, len(headers))
    ws.column_dimensions["B"].width = 14
    ws.column_dimensions["C"].width = 26
    for i in range(4, len(headers) + 1):
        ws.column_dimensions[get_column_letter(i)].width = 11
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
