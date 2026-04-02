"""
Annotation Quality Checker
Validates annotation datasets for completeness, consistency, and label distribution.
"""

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
