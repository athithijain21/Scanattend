"""Run the pipeline on generated sample photos and report accuracy."""
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scanattend.pipeline import Student, process_sheet  # noqa: E402
from scanattend.recognize import MarkClassifier  # noqa: E402


def main(folder: str):
    folder = Path(folder)
    cases = json.loads((folder / "truth.json").read_text())
    clf = MarkClassifier()
    tot = dict(rows=0, usn_ok=0, auto=0, auto_ok=0, flagged=0, unclear=0, unclear_flagged=0,
               wrong_unflagged=0)
    for case in cases:
        roster = [Student(id=i + 1, sl_no=s["sl_no"], name=s["name"], usn=s["usn"])
                  for i, s in enumerate(case["roster"])]
        truth = {s["usn"]: m for s, m in zip(case["roster"], case["marks"])}
        t = time.time()
        res = process_sheet(cv2.imread(str(folder / case["file"])), roster, clf)
        dt = time.time() - t
        c = dict(rows=len(res.rows), usn_ok=0, auto=0, auto_ok=0, flagged=0, unclear=0,
                 unclear_flagged=0, wrong_unflagged=0)
        for i, row in enumerate(res.rows):
            exp_student = roster[i] if i < len(roster) else None
            if row.student and exp_student and row.student.id == exp_student.id \
                    and row.match_method.startswith("usn"):
                c["usn_ok"] += 1
            true_mark = truth.get(row.student.usn) if row.student else None
            if true_mark not in ("P", "AB"):
                c["unclear"] += 1
                if row.flagged:
                    c["unclear_flagged"] += 1
                else:
                    c["wrong_unflagged"] += 1
                    print(f"   !! unclear accepted: row {i} {row.usn_read} -> {row.mark}")
                continue
            if row.flagged:
                c["flagged"] += 1
            else:
                c["auto"] += 1
                if row.mark == true_mark:
                    c["auto_ok"] += 1
                else:
                    c["wrong_unflagged"] += 1
                    print(f"   !! wrong: row {i} {row.usn_read} true={true_mark} got={row.mark} "
                          f"conf={row.confidence:.2f}")
        for k in tot:
            tot[k] += c[k]
        print(f"{case['file']} lvl{case['level']}  rows {c['rows']}/{len(roster)}  "
              f"USN read {c['usn_ok']}/{len(roster)}  auto {c['auto']} (correct {c['auto_ok']})  "
              f"flagged {c['flagged']}  unclear caught {c['unclear_flagged']}/{c['unclear']}  "
              f"cols={res.columns}  {dt:.1f}s  warn={res.warnings}")
    print("\nTOTAL", tot)
    clear = tot["auto"] + tot["flagged"]
    print(f"USN accuracy: {tot['usn_ok'] / max(tot['rows'], 1):.1%}")
    print(f"Clear marks auto-accepted: {tot['auto'] / max(clear, 1):.1%}, "
          f"accuracy of auto-accepted: {tot['auto_ok'] / max(tot['auto'], 1):.1%}")
    print(f"Unclear marks caught: {tot['unclear_flagged']}/{tot['unclear']}")
    print(f"Silent errors: {tot['wrong_unflagged']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "samples")
