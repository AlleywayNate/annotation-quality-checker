"""
Annotation Quality Checker
Validates annotation datasets for completeness, consistency, and label distribution.
Designed for AI training data workflows where annotation quality directly impacts model performance.
"""

import csv
import json
from dataclasses import dataclass, field
from typing import Optional


REQUIRED_FIELDS = {"id", "text", "label", "annotator_id"}


@dataclass
class AnnotationRecord:
    id: str
    text: str
    label: str
    annotator_id: str
    confidence: Optional[float] = None
    notes: Optional[str] = None


@dataclass
class QualityReport:
    total_records: int = 0
    valid_records: int = 0
    issues: list[dict] = field(default_factory=list)
    label_distribution: dict[str, int] = field(default_factory=dict)
    annotator_stats: dict[str, int] = field(default_factory=dict)
    low_confidence_count: int = 0
    duplicate_ids: list[str] = field(default_factory=list)

    @property
    def completeness_rate(self) -> float:
        return round(self.valid_records / self.total_records, 3) if self.total_records else 0.0

    @property
    def passed(self) -> bool:
        return len(self.issues) == 0

    def to_dict(self) -> dict:
        return {
            "total_records": self.total_records,
            "valid_records": self.valid_records,
            "completeness_rate": self.completeness_rate,
            "passed": self.passed,
            "issue_count": len(self.issues),
            "issues": self.issues,
            "label_distribution": self.label_distribution,
            "annotator_stats": self.annotator_stats,
            "low_confidence_count": self.low_confidence_count,
            "duplicate_ids": self.duplicate_ids,
        }


def validate_record(record: dict, valid_labels: Optional[set] = None) -> list[str]:
    """Validate a single annotation record. Returns list of issue strings."""
    issues = []

    for field_name in REQUIRED_FIELDS:
        if field_name not in record:
            issues.append(f"Missing required field: '{field_name}'")
        elif not str(record[field_name]).strip():
            issues.append(f"Empty value for required field: '{field_name}'")

    if valid_labels and "label" in record:
        if record["label"] not in valid_labels:
            issues.append(f"Invalid label '{record['label']}' — must be one of: {sorted(valid_labels)}")

    if "confidence" in record and record["confidence"] is not None:
        try:
            conf = float(record["confidence"])
            if not (0.0 <= conf <= 1.0):
                issues.append(f"Confidence {conf} out of range [0.0, 1.0]")
        except (ValueError, TypeError):
            issues.append(f"Confidence must be a number, got: '{record['confidence']}'")

    return issues


def check_dataset(
    records: list[dict],
    valid_labels: Optional[set] = None,
    low_confidence_threshold: float = 0.6,
) -> QualityReport:
    """Run quality checks on a full annotation dataset."""
    report = QualityReport(total_records=len(records))
    seen_ids: dict[str, int] = {}

    for i, record in enumerate(records):
        record_id = str(record.get("id", f"row_{i}"))
        row_issues = validate_record(record, valid_labels)

        if row_issues:
            for issue in row_issues:
                report.issues.append({"record_id": record_id, "row": i, "issue": issue})
        else:
            report.valid_records += 1

        label = record.get("label", "")
        if label:
            report.label_distribution[label] = report.label_distribution.get(label, 0) + 1

        ann = record.get("annotator_id", "")
        if ann:
            report.annotator_stats[ann] = report.annotator_stats.get(ann, 0) + 1

        if "confidence" in record and record["confidence"] is not None:
            try:
                if float(record["confidence"]) < low_confidence_threshold:
                    report.low_confidence_count += 1
            except (ValueError, TypeError):
                pass

        if record_id in seen_ids:
            if record_id not in report.duplicate_ids:
                report.duplicate_ids.append(record_id)
        seen_ids[record_id] = i

    return report


def load_csv(filepath: str) -> list[dict]:
    """Load annotation records from a CSV file."""
    records = []
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "confidence" in row and row["confidence"]:
                try:
                    row["confidence"] = float(row["confidence"])
                except ValueError:
                    pass
            records.append(dict(row))
    return records


def load_json(filepath: str) -> list[dict]:
    """Load annotation records from a JSON file (list of objects)."""
    with open(filepath, encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    sample_data = [
        {"id": "1", "text": "The sky is blue.", "label": "factual", "annotator_id": "ann_01", "confidence": 0.95},
        {"id": "2", "text": "Pizza is great!", "label": "opinion", "annotator_id": "ann_02", "confidence": 0.88},
        {"id": "3", "text": "", "label": "factual", "annotator_id": "ann_01", "confidence": 0.70},
        {"id": "4", "text": "Water is wet.", "label": "unknown_label", "annotator_id": "ann_03", "confidence": 0.40},
        {"id": "2", "text": "Duplicate ID.", "label": "factual", "annotator_id": "ann_01", "confidence": 0.80},
    ]

    valid_labels = {"factual", "opinion", "question", "other"}
    report = check_dataset(sample_data, valid_labels=valid_labels)

    import json as _json
    print(_json.dumps(report.to_dict(), indent=2))
