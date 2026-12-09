# ScanAttend

**Smart attendance sheet scanning and auto-upload system for faculty.**
ETP project. Guide: Dr. Vijetha U, Department of ICBS.

Faculty photograph the filled paper attendance sheet. ScanAttend straightens the photo, finds the table, reads every student's **USN** and the handwritten **P / AB** mark, matches each row to the class list, and asks the faculty to check **only** the marks it is unsure about. The verified attendance is then uploaded to **Contineo** or exported as Excel / CSV.

```
Capture sheet → Preprocess image → Recognise marks → Mark clear? ──yes──→ Attendance record → Upload to Contineo
                (crop, deskew,     (OCR: P / AB        │                      ▲                  (or Excel / CSV)
                 detect grid)       + USN per row)     no → Faculty verifies ─┘
```

---

## 1. Install (one time)

You need **Python 3.10+** and **Tesseract OCR 5**.

**Tesseract**
- Windows: install from https://github.com/UB-Mannheim/tesseract/wiki (keep the default folder `C:\Program Files\Tesseract-OCR`; ScanAttend finds it there automatically).
- Ubuntu / Debian: `sudo apt install tesseract-ocr`
- macOS: `brew install tesseract`

**Python packages**, from inside this folder:
```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

## 2. Run

```bash
python run.py
```
Open **http://localhost:5000**, create a faculty account, then:

1. **Create a class** (e.g. *CSBS III Sem - A*, course code, course name).
2. **Add the student list**: upload an Excel/CSV with *Sl No, Name, USN* columns (see `sample_data/sample_roster.csv`), or paste `USN, Name` lines.
3. *(Optional)* Click **Printable sheet** to print a sheet laid out for the best accuracy. Any ruled sheet with a USN column and a P/AB column also works.
4. **Scan sheet** → pick class, date and hour → take or upload the photo → **Read attendance**.
5. **Verify**: highlighted rows need one tap each (P or AB). Everything else is filled in already.
6. **Save** → **Upload to Contineo**, or download **Excel / CSV**.

To try it without a real sheet: create a class, upload `sample_data/sample_roster.csv`, and scan `sample_data/sample_sheet_photo.jpg`.

### Using a phone

Run the server on a laptop and open it from a phone on the **same Wi-Fi** (the address is printed when the server starts).

- **Phone camera** button: works over plain `http`, opens the phone's normal camera.
- **Live camera** inside the page (with a "hold steady / too dark" guide) needs a secure connection. Start with
  `python run.py --https`, open `https://<laptop-ip>:5000` on the phone, and accept the certificate warning once.

---

## 3. Connecting to Contineo

Contineo does not publish an open API, so the upload target is configurable with environment variables:

| `CONTINEO_MODE` | What happens on **Upload to Contineo** |
|---|---|
| `mock` *(default)* | Sent to the built-in **demo Contineo server** (`/mock-contineo`), which shows exactly what was received. Use this for demos and evaluation. |
| `api` | `POST`ed as JSON to `CONTINEO_BASE_URL + CONTINEO_ATTENDANCE_PATH` with `Authorization: Bearer CONTINEO_API_TOKEN`. Use this once the college's Contineo admin / IT team provides an import endpoint and token. |
| `export` | The upload button is hidden; faculty download the Excel file and import it on Contineo. |

Other settings: `CONTINEO_PRESENT_CODE` (default `P`), `CONTINEO_ABSENT_CODE` (default `A`), `MIN_ATTENDANCE` (default `85`, used to highlight shortage), `MARK_CONFIDENCE` (default `0.80`, a higher value sends more marks for review).

Example (Windows PowerShell):
```powershell
$env:CONTINEO_MODE="api"; $env:CONTINEO_BASE_URL="https://contineo.example.edu"; $env:CONTINEO_API_TOKEN="..."
python run.py
```

JSON sent to the portal:
```json
{ "source": "ScanAttend",
  "faculty": {"name": "...", "email": "...", "portal_user": "..."},
  "course": {"code": "24CB31", "name": "Data Structures", "section": "CSBS III Sem - A", "portal_course_id": "..."},
  "date": "2026-12-09", "period": "2",
  "summary": {"total": 30, "present": 24, "absent": 6},
  "attendance": [{"usn": "4SO24CB039", "name": "Neha P Devadiga", "status": "P"}, ...] }
```
Excel/CSV export columns: `Sl No, USN, Student Name, Course Code, Course Name, Class, Date, Period, Attendance`. If Contineo's bulk-import template uses different headers, change `EXPORT_HEADERS` / `build_rows` in `scanattend/portal.py`.

---

## 4. How it works

| Module (synopsis) | File | What it does |
|---|---|---|
| Faculty app (web / mobile) | `templates/`, `static/` | Login, classes, camera capture, verification, upload |
| Image processing | `scanattend/vision.py` | Finds the page and the table, corrects perspective and tilt, evens out shadows, and detects ruled lines to locate every row and cell |
| Mark recognition (OCR) | `scanattend/recognize.py` | **USN:** Tesseract on the printed text, repaired using the VTU USN pattern (`4SO24CB039` = digit, 2 letters, 2 digits, 2 letters, 3 digits), so `0/O`, `5/S`, `8/B` mix-ups are fixed. **Mark:** combines letter shape (P is narrow, AB is wide), Tesseract limited to P/A/B, and a k-NN model that **learns from the faculty's corrections**. Gives a confidence score; blank, scribbled, overwritten and low-confidence marks are flagged |
| Verification | `templates/review.html`, `static/review.js` | Shows each flagged mark's cropped image with one-tap P / AB; students not found on the sheet are listed too |
| Backend + database | `scanattend/app.py`, `scanattend/db.py`, `scanattend/pipeline.py` | Matches rows to the class list (exact USN → closest USN within 2 characters → name → sheet order, always flagged when not exact) and stores attendance per class, date and hour in SQLite |
| Upload / export | `scanattend/portal.py` | Contineo upload, Excel/CSV export, class attendance register with % and shortage highlighting |

**Safety rules built in**
- A mark is only accepted automatically when the recogniser is confident. Anything else waits for the faculty.
- Attendance can't be saved until every student on the class list has a mark.
- The same student can't be marked twice, even across multiple pages.
- Re-scanning a class/date/hour that was already uploaded asks for confirmation.
- Each faculty member only sees their own classes.

## 5. Tests and measured accuracy

```bash
python tests/make_samples.py samples      # generates realistic phone photos of filled sheets
python tests/evaluate.py samples          # accuracy report
python tests/test_end_to_end.py           # full web flow: register → scan → verify → upload → export
```
The sample photos have hand-drawn P/AB marks of varying size and slant, perspective, rotation, shadows, blur, noise and JPEG compression, plus deliberately unclear marks (blank, scribbled, overwritten).

| Test set | Rows | USN matched | Clear marks auto-accepted | Accuracy of auto-accepted marks | Unclear marks caught |
|---|---|---|---|---|---|
| Normal phone photos | 169 | 100 % | 97.5 % | 100 % | 12 / 12 |
| Incl. very blurry / tilted photos | 234 | 93.6 % (rest flagged) | 90 % | 100 % | 25 / 25 |

These numbers come from synthetic photos. Real handwriting varies more, so expect more rows to be flagged at first. Each verified scan teaches the recogniser, and the flag rate drops as it learns.

**Tips for best results:** keep the whole table inside the photo, avoid strong shadows, write P / AB inside the box, and strike out and re-write clearly rather than writing over a mark.

## 6. Project structure
```
run.py                 start the server
scanattend/
  app.py               web routes
  pipeline.py          photo → rows → roster matching
  vision.py            image processing / grid detection
  recognize.py         USN OCR + P/AB classifier
  portal.py            Contineo upload + Excel/CSV
  sheets.py            printable sheet PDF + roster import
  db.py                SQLite schema
templates/, static/    faculty web app
tests/                 sample generator, accuracy evaluation, end-to-end test
sample_data/           sample roster + sample sheet photo
instance/              database and uploaded photos (created on first run)
```
