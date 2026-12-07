"""Render a random, stratified spot-check sample of the ucf review decisions.

Usage: python render_spotcheck.py <ucf_review_dir> <index.tsv> <out_dir> [n=25] [seed=0]
"""
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ucf_decisions import DECISIONS

root, index_tsv, outdir = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 25
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 0
TILE, COLS, PER = 520, 3, 9
CLASSES = ["oil", "pipe", "water"]
COLORS = {0: (0, 0, 255), 1: (0, 220, 255), 2: (255, 200, 0)}

rows = {int(r["id"]): r for r in csv.DictReader(open(index_tsv), delimiter="\t")}
keep_ids = [i for i, (c, _) in DECISIONS.items() if c == "keep"]
drop_ids = [i for i, (c, _) in DECISIONS.items() if c != "keep"]
rng = random.Random(SEED)
n_keep = round(N * len(keep_ids) / len(DECISIONS))
sample = sorted(rng.sample(keep_ids, n_keep) + rng.sample(drop_ids, N - n_keep))
rng.shuffle(sample)  # do not group keeps and drops together

outdir.mkdir(parents=True, exist_ok=True)
tiles, lines = [], []
for k, i in enumerate(sample, 1):
    stem = rows[i]["stem"]
    path = sorted(root.glob(f"*/images/*{stem}.rf.*"))[0]
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    lbl = path.parent.parent / "labels" / (path.stem + ".txt")
    polys = [ln.split() for ln in lbl.read_text().splitlines() if ln.strip()] if lbl.exists() else []
    over = img.copy()
    for r in polys:
        pts = (np.array(list(map(float, r[1:]))).reshape(-1, 2) * [w, h]).astype(np.int32)
        cv2.fillPoly(over, [pts], COLORS[int(r[0])])
    img = cv2.addWeighted(over, 0.25, img, 0.75, 0)
    for j, r in enumerate(polys):
        pts = (np.array(list(map(float, r[1:]))).reshape(-1, 2) * [w, h]).astype(np.int32)
        cv2.polylines(img, [pts], True, COLORS[int(r[0])], max(2, w // 250))
        cx, cy = pts.mean(0).astype(int)
        fs = max(0.6, w / 700)
        text, org = f"{j}:{CLASSES[int(r[0])]}", (int(cx), int(cy))
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 5)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2)
    s = TILE / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)))
    tile = np.full((TILE + 30, TILE, 3), 255, np.uint8)
    tile[30:30 + img.shape[0], :img.shape[1]] = img
    code = DECISIONS[i][0]
    color = (0, 140, 0) if code == "keep" else (0, 0, 200)
    cv2.putText(tile, f"S{k:02d}  (#{i})  -> {code.upper()}", (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    tiles.append(tile)
    lines.append(f"S{k:02d}\t#{i}\t{code}\t{DECISIONS[i][1]}")

for g in range(0, len(tiles), PER):
    chunk = tiles[g:g + PER]
    while len(chunk) % COLS:
        chunk.append(np.full_like(tiles[0], 255))
    grid = np.vstack([np.hstack(chunk[j:j + COLS]) for j in range(0, len(chunk), COLS)])
    cv2.imwrite(str(outdir / f"spotcheck_{g // PER + 1}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
(outdir / "spotcheck.tsv").write_text("sample\treview_id\tdecision\treason\n" + "\n".join(lines) + "\n")
print(f"{len(sample)} samples ({n_keep} keep, {N - n_keep} drop)")
print("\n".join(lines))
