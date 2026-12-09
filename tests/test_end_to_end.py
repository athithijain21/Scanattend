"""
End-to-end test of the web app: register -> class -> roster -> scan photo ->
verify flagged rows -> save -> upload to (demo) Contineo -> export.

    python tests/test_end_to_end.py
"""
import io
import json
import re
import sys
import tempfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from make_samples import make_case  # noqa: E402
from scanattend.app import create_app  # noqa: E402


def main():
    tmp = Path(tempfile.mkdtemp())
    app = create_app({"DATABASE": str(tmp / "t.db"), "TESTING": True})
    c = app.test_client()

    r = c.post("/register", data=dict(name="Dr. Vijetha U", email="v@sjec.in", department="ICBS",
                                      password="secret12"), follow_redirects=True)
    assert r.status_code == 200 and b"Hello" in r.data, "register failed"

    r = c.post("/classes/new", data=dict(name="CSBS III Sem - A", course_code="24CB31",
                                         course_name="Data Structures"))
    class_id = int(re.search(r"/classes/(\d+)", r.headers["Location"]).group(1))

    roster, marks, photo = make_case(30, seed=4242, level=2, unclear=3)
    csv_text = "Sl No,Name,USN\n" + "\n".join(f"{s['sl_no']},{s['name']},{s['usn']}" for s in roster)
    r = c.post(f"/classes/{class_id}/roster",
               data={"file": (io.BytesIO(csv_text.encode()), "roster.csv")},
               content_type="multipart/form-data", follow_redirects=True)
    assert b"30 student(s) added" in r.data, "roster import failed"

    r = c.get(f"/classes/{class_id}/sheet.pdf")
    assert r.data[:4] == b"%PDF", "sheet pdf failed"

    ok, jpg = cv2.imencode(".jpg", photo)
    r = c.post("/api/scan", data={"class_id": class_id, "date": "2026-12-09", "period": "2",
                                  "image": (io.BytesIO(jpg.tobytes()), "sheet.jpg")},
               content_type="multipart/form-data")
    j = r.get_json()
    assert r.status_code == 200, j
    print(f"scan: {j['rows']} rows, {j['flagged']} need review")
    sid = j["session_id"]

    r = c.get(f"/sessions/{sid}/review")
    assert r.status_code == 200
    scan = json.loads(re.search(rb"window.SCAN = (.*?);\n", r.data).group(1))

    # simulate faculty: accept auto marks, decide flagged ones using the truth
    truth = {s["usn"]: m for s, m in zip(roster, marks)}
    by_usn = {s["usn"]: s for s in roster}
    db_ids = {}
    for row in scan["rows"]:
        if row["student_id"]:
            db_ids[row["usn"]] = row["student_id"]
    entries, wrong_auto = [], 0
    for row in scan["rows"]:
        if not row["student_id"]:
            continue
        true = truth[row["usn"]]
        decided = true if true in ("P", "AB") else "AB"   # unreadable → faculty decides
        if not row["flagged"] and row["mark"] != decided:
            wrong_auto += 1
        entries.append({"student_id": row["student_id"], "status": row["mark"] if not row["flagged"] else decided,
                        "source": "verified" if row["flagged"] else "auto"})
    for m in scan["missing"]:
        entries.append({"student_id": m["id"], "status": "P", "source": "manual"})
    r = c.post(f"/api/sessions/{sid}/save", json={"entries": entries, "samples": []})
    assert r.status_code == 200, r.get_json()
    print(f"saved {len(entries)} entries; wrong auto-accepted marks: {wrong_auto}")

    r = c.post(f"/sessions/{sid}/upload", follow_redirects=True)
    assert b"Uploaded to" in r.data, r.data[:2000]
    ref = re.search(rb"CTN-\d+-\d+", r.data).group(0).decode()
    print("uploaded to demo Contineo, reference", ref)

    r = c.get(f"/sessions/{sid}/export.xlsx")
    assert r.data[:2] == b"PK"
    r = c.get(f"/sessions/{sid}/export.csv")
    lines = r.data.decode("utf-8-sig").strip().splitlines()
    assert len(lines) == 31, len(lines)
    r = c.get(f"/classes/{class_id}/register.xlsx")
    assert r.data[:2] == b"PK"
    r = c.get("/mock-contineo")
    assert ref.encode() in r.data
    # re-scan after upload must warn
    r = c.post("/api/scan", data={"class_id": class_id, "date": "2026-12-09", "period": "2",
                                  "image": (io.BytesIO(jpg.tobytes()), "sheet.jpg")},
               content_type="multipart/form-data")
    assert r.status_code == 409
    # another faculty can't see this class
    c2 = app.test_client()
    c2.post("/register", data=dict(name="Other", email="o@x.in", password="secret12"))
    assert c2.get(f"/classes/{class_id}").status_code == 404
    assert c2.get(f"/sessions/{sid}/export.csv").status_code == 404
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
