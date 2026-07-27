Put your cases file here as `cases.json`.

Expected shape — a list of objects (or `{"cases": [...]}`):

```json
[
  {
    "case_id": "alarb_0001",
    "label": "Plaintiff",
    "arabic":  "نص القضية بالعربية ...",
    "english": "Case text in English ..."
  }
]
```

Field names are configurable in `configs/prompts.py`
(`AR_KEY`, `EN_KEY`, `ID_KEY`, `LABEL_KEY`).

`cases.json` is gitignored by default in case the data is not
redistributable. Remove that line from `.gitignore` if you want it tracked.
