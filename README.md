# Annotation Quality Checker

A Python tool for validating AI training annotation datasets before they enter a model pipeline. Catches completeness issues, invalid labels, confidence outliers, and duplicate records.

## What It Does

- Validates required fields (id, text, label, annotator_id)
- Checks labels against an allowed set
- Flags confidence scores outside [0.0, 1.0]
- Detects duplicate record IDs
- Tracks per-label and per-annotator distribution
- Generates a structured quality report with pass/fail status

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

## Example

```python
from checker import check_dataset

records = [
    {"id": "1", "text": "The sky is blue.", "label": "factual", "annotator_id": "ann_01", "confidence": 0.95},
    {"id": "2", "text": "",                 "label": "opinion", "annotator_id": "ann_02", "confidence": 0.50},
    {"id": "1", "text": "Duplicate ID.",    "label": "factual", "annotator_id": "ann_01", "confidence": 0.80},
]

report = check_dataset(records, valid_labels={"factual", "opinion", "question", "other"})
print(report.to_dict())
# {
#   "total_records": 3, "valid_records": 1, "completeness_rate": 0.333,
#   "passed": False, "issue_count": 2, "duplicate_ids": ["1"], ...
# }
```

## Supported Input Formats

- Python list of dicts (in-memory)
- CSV via `load_csv(filepath)`
- JSON via `load_json(filepath)`

## Structure

```
checker.py          # Core validation logic
tests/
  test_checker.py   # Full test suite (22 tests)
```
