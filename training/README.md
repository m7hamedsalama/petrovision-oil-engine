# Training

Everything needed to reproduce `oil_leak_seg_v1` from public data.

```
training/
├── notebooks/
│   └── oil_leak_training.ipynb   # Kaggle notebook: download -> merge + SAM -> clean -> train -> evaluate
└── data_review/                  # the manual label review of the ucf subset
    ├── render_grids.py           # draw every photo with its polygons, 9 per sheet
    ├── ucf_decisions.py          # one decision + reason per original photo (keep / coarse / wrong / ...)
    ├── apply_ucf_review.py       # build the cleaned subset + decisions.csv
    ├── render_spotcheck.py       # random stratified sample to check the decisions by a second person
    └── decisions.csv             # the decisions, for the report
```

## Reproduce

1. Kaggle: new notebook, upload `notebooks/oil_leak_training.ipynb`, GPU T4.
2. Add the Secret `ROBOFLOW_API_KEY`.
3. Make the cleaned ucf dataset and add it as an Input (`ucf-clean`):
   ```bash
   # from the ucf subset exported by section 5.5 of the notebook (ucf_review.zip, extracted)
   python training/data_review/render_grids.py   ucf_review/ review/
   python training/data_review/apply_ucf_review.py ucf_review/ review/index.tsv ucf_clean/
   python training/data_review/render_spotcheck.py ucf_review/ review/index.tsv spotcheck/ 25 0
   ```
4. Save & Run All (Commit). Download `best_clean_s.pt`, rename it to `oil_leak_seg_v1.pt`, publish it as a
   GitHub Release asset.

Results and limitations: `docs/MODEL_CARD.md`.
