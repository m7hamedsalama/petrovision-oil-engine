"""Apply the ucf review decisions: build a cleaned YOLO-seg folder + decisions.csv.

Usage:
  python apply_ucf_review.py <ucf_review_dir> <index.tsv> <out_dir>
"""
import collections
import csv
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ucf_decisions import DECISIONS

src, index_tsv, out = map(Path, sys.argv[1:4])
CLASSES = ["oil_leak", "pipe_leak", "water"]

def stem_of(name):
    return re.sub(r"\.rf\.[0-9a-f]+$", "", Path(name).stem).split("__")[-1]

rows = list(csv.DictReader(open(index_tsv), delimiter="\t"))
assert len(rows) == len(DECISIONS), (len(rows), len(DECISIONS))
dec_by_stem = {r["stem"]: DECISIONS[int(r["id"])] for r in rows}

if out.exists():
    shutil.rmtree(out)
kept_files, dropped_files = [], []
for split in ["train", "valid", "test"]:
    (out / split / "images").mkdir(parents=True)
    (out / split / "labels").mkdir(parents=True)
    for img in sorted((src / split / "images").glob("*")):
        code, _ = dec_by_stem[stem_of(img.name)]
        lbl = src / split / "labels" / (img.stem + ".txt")
        if code == "keep":
            shutil.copy(img, out / split / "images" / img.name)
            if lbl.exists():
                shutil.copy(lbl, out / split / "labels" / lbl.name)
            kept_files.append(f"{split}/{img.name}")
        else:
            dropped_files.append(f"{split}/{img.name}")

shutil.copy(src / "data.yaml", out / "data.yaml")
(out / "dropped_files.txt").write_text("\n".join(dropped_files) + "\n")

with open(out / "decisions.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "stem", "split", "copies", "n_inst", "classes", "decision", "reason"])
    for r in rows:
        code, reason = DECISIONS[int(r["id"])]
        w.writerow([r["id"], r["stem"], r["split"], r["copies"], r["n_inst"], r["classes"], code, reason])

# Summary
by_code = collections.Counter(c for c, _ in DECISIONS.values())
print("Originals by decision:", dict(by_code))
print(f"Images kept: {len(kept_files)}  dropped: {len(dropped_files)}")
for split in ["train", "valid", "test"]:
    n = len(list((out / split / "images").glob("*")))
    inst = collections.Counter()
    for t in (out / split / "labels").glob("*.txt"):
        for line in t.read_text().split("\n"):
            if line.strip():
                inst[CLASSES[int(line.split()[0])]] += 1
    print(f"  {split}: {n} images, instances {dict(inst)}")
