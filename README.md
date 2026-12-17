# ScanAttend

**Smart attendance sheet scanning and auto-upload system for faculty.**

ETP project. Guide: Dr. Vijetha U, Department of ICBS.

## Team

| Sl.No. | Name       | USN        |

| 1 | Neha P Devadiga | 4SO24CB039 |
| 2 | N Athithi Jain  | 4SO24CB038 |
| 3 | Mohammed Affan  | 4SO24CB037 |
| 4 | M A Mohammed    | 4SO24CB032 |
| 5 | Mohammed Saahil | 4SO24CB064 |
| 6 | Mohammad Rishaad| 4S024CB036 |
## Overview

Faculty photograph the filled paper attendance sheet. ScanAttend straightens the photo, finds the table, reads every student's **USN** and the handwritten **P / AB** mark, matches each row to the class list, and asks the faculty to check **only** the marks it is unsure about. The verified attendance is then uploaded to **Contineo** or exported as Excel / CSV.

```
Capture sheet → Preprocess image → Recognise marks → Mark clear? ──yes──→ Attendance record → Upload to Contineo
                (crop, deskew,     (OCR: P / AB        │                      ▲                  (or Excel / CSV)
                 detect grid)       + USN per row)     no → Faculty verifies ─┘
```

---

## Screenshots

One complete run on a real attendance register: 65 students, 3 photos, running-count marks.

**1. Log in**: faculty sign in or create an account.

![Login page](screenshots/01-login.png)

**2. Create a class**: enter the class, course code and course name, and choose how attendance is marked.

![Dashboard with the new class form](screenshots/02-create-class.png)

**3. Add the student list**: upload an Excel/CSV file or paste the USNs and names.

![Class page with 65 students added](screenshots/03-class-list.png)

**4. Scan the sheet**: pick the class, date and hour, then add the photos.

![Scan page with three register photos](screenshots/04-scan-sheet.png)

**5. Review the marks**: each student is shown with the cropped handwriting, the mark that was read and its confidence.

![Verify page showing all students](screenshots/05-verify-all.png)

**6. Check only the unsure rows**: here 1 of 65 rows needs the faculty's decision.

![Verify page showing the one flagged row](screenshots/06-verify-needs-check.png)

**7. Save**: the verified record (60 present, 5 absent) is ready to upload or download as Excel/CSV.

![Saved attendance record](screenshots/07-attendance-saved.png)

**8. Upload to Contineo**: the record as received by the built-in demo Contineo server.

![Demo Contineo server showing the received record](screenshots/08-contineo-upload.png)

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

### Mark styles and sheet types

Each class has a default (set when creating the class, changeable on the Scan page):

| How attendance is marked | Present | Absent |
|---|---|---|
| **P / AB** | `P` | `AB` |
| **P / A** | `P` | `A` |
| **Running count** | the student's number goes up by one (`1 2 3 4`) | `A`, or the same number written again (`3 3`) |

| Sheet type | Use for |
|---|---|
| **Single sheet** | One sheet per class/day with a single mark column (or pick the column under *Advanced*) |
| **Register** | The bound attendance register: Sl / USN / Name and many date columns, usually a two-page spread. Photograph the open register with both pages. Pick the **date column** by the number printed at its top, or leave it empty for the latest filled column. Upload one photo per spread; a class over several spreads is one scan with several photos. |

Running count always uses the register layout. How a register is read:
- column lines are found as slanted lines, so tilt, perspective and the curl near the binding are tolerated;
- the narrow gap at the binding is detected and skipped, so date columns keep the register's numbering;
- each student's row is located from the handwritten USN, then followed across both pages along the printed rulings and the handwriting itself (people often write above or below the line, differently on each page);
- **A vs number**: absences are usually written in a different colour (red). The two ink colours are separated automatically per register; where there's no second colour, the shape of the letter is used;
- **repeated number** (absent) vs **next number** (present): the last digit is compared with the student's previous number, so no digit recognition is needed;
- handwritten USNs are matched to the class list **in order** (registers list students in roll order), so a badly written USN is still matched; rows whose match can't be confirmed are flagged.

On the sample register (65 students, 3 photos) the absences read for date columns 7, 10 and 20 match the register's own "No. of students absent" totals exactly; for columns 1 and 15 the one remaining absence in each was flagged for the faculty (a black-ink A, and a blank cell).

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
| Register reader | `scanattend/register.py`, `register_marks.py`, `register_pipeline.py` | Column lines, binding gap, row tracking across curled pages, running-count / P-A / P-AB decisions, in-order USN matching |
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
  register.py          register layout: columns, binding, rows across pages
  register_marks.py    A / number / repeated number, P/A shapes
  register_pipeline.py register page -> rows matched to the class list
  portal.py            Contineo upload + Excel/CSV
  sheets.py            printable sheet PDF + roster import
  db.py                SQLite schema
templates/, static/    faculty web app
tests/                 sample generator, accuracy evaluation, end-to-end test
sample_data/           sample roster + sample sheet photo
screenshots/           images used in this README
instance/              database and uploaded photos (created on first run)
```
