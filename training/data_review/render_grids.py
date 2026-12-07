"""Render review grids for the ucf subset: one tile per original image, polygons numbered."""
import collections
import glob
import os
import sys

import cv2
import numpy as np

ROOT, OUTDIR = sys.argv[1], sys.argv[2]
PER_GRID, COLS, TILE = 9, 3, 520
CLASSES = ["oil", "pipe", "water"]
COLORS = {0: (0, 0, 255), 1: (0, 220, 255), 2: (255, 200, 0)}  # BGR: oil red, pipe yellow, water cyan

os.makedirs(OUTDIR, exist_ok=True)
stems = collections.defaultdict(list)
for p in sorted(glob.glob(f"{ROOT}/*/images/*")):
    b = os.path.basename(p).split("ucf-hbgtt__se-spill-data__")[-1].split(".rf.")[0]
    stems[b].append(p)

order = sorted(stems)
index_lines = []
tiles = []
for i, stem in enumerate(order):
    path = stems[stem][0]
    img = cv2.imread(path)
    h, w = img.shape[:2]
    lbl = path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    rows = [ln.split() for ln in open(lbl).read().splitlines() if ln.strip()] if os.path.exists(lbl) else []
    overlay = img.copy()
    for r in rows:
        c = int(r[0])
        pts = (np.array(list(map(float, r[1:]))).reshape(-1, 2) * [w, h]).astype(np.int32)
        cv2.fillPoly(overlay, [pts], COLORS[c])
    img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)
    for k, r in enumerate(rows):
        c = int(r[0])
        pts = (np.array(list(map(float, r[1:]))).reshape(-1, 2) * [w, h]).astype(np.int32)
        cv2.polylines(img, [pts], True, COLORS[c], max(2, w // 250))
        cx, cy = pts.mean(0).astype(int)
        txt = f"{k}:{CLASSES[c]}"
        fs = max(0.6, w / 700)
        cv2.putText(img, txt, (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 5)
        cv2.putText(img, txt, (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2)
    scale = TILE / max(h, w)
    img = cv2.resize(img, (int(w * scale), int(h * scale)))
    tile = np.full((TILE + 30, TILE, 3), 255, np.uint8)
    tile[30:30 + img.shape[0], :img.shape[1]] = img
    cv2.putText(tile, f"#{i}  {stem[:28]}  n={len(rows)}", (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    tiles.append(tile)
    split = path.split("/")[-3]
    index_lines.append(f"{i}\t{stem}\t{split}\t{len(stems[stem])}\t{len(rows)}\t" +
                       ",".join(CLASSES[int(r[0])] for r in rows))

for g in range(0, len(tiles), PER_GRID):
    chunk = tiles[g:g + PER_GRID]
    while len(chunk) % COLS:
        chunk.append(np.full_like(tiles[0], 255))
    rows_img = [np.hstack(chunk[j:j + COLS]) for j in range(0, len(chunk), COLS)]
    cv2.imwrite(f"{OUTDIR}/grid_{g // PER_GRID:02d}.jpg", np.vstack(rows_img), [cv2.IMWRITE_JPEG_QUALITY, 85])

open(f"{OUTDIR}/index.tsv", "w").write("id\tstem\tsplit\tcopies\tn_inst\tclasses\n" + "\n".join(index_lines))
print(len(order), "originals ->", (len(tiles) + PER_GRID - 1) // PER_GRID, "grids")
