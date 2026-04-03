import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from checker import validate_record, check_dataset, QualityReport


VALID_LABELS = {"factual", "opinion", "question", "other"}

def make_record(**kwargs):
    base = {"id": "1", "text": "Some text.", "label": "factual", "annotator_id": "ann_01"}
    base.update(kwargs)
    return base


def test_valid_record_no_issues():
    assert validate_record(make_record(confidence=0.9), VALID_LABELS) == []

def test_missing_required_field():
    record = {"id": "1", "text": "hello", "label": "factual"}
    issues = validate_record(record)
    assert any("annotator_id" in i for i in issues)

def test_empty_text_flagged():
    issues = validate_record(make_record(text=""))
    assert any("text" in i for i in issues)

def test_empty_id_flagged():
    issues = validate_record(make_record(id=""))
    assert any("id" in i for i in issues)

def test_invalid_label_flagged():
    issues = validate_record(make_record(label="garbage_label"), VALID_LABELS)
    assert any("label" in i for i in issues)

def test_valid_label_passes():
    for label in VALID_LABELS:
        issues = validate_record(make_record(label=label), VALID_LABELS)
        assert not any("label" in i for i in issues)

def test_confidence_out_of_range_high():
    issues = validate_record(make_record(confidence=1.5))
    assert any("Confidence" in i for i in issues)

def test_confidence_out_of_range_low():
    issues = validate_record(make_record(confidence=-0.1))
    assert any("Confidence" in i for i in issues)

def test_confidence_valid_boundary_values():
    for val in [0.0, 0.5, 1.0]:
        issues = validate_record(make_record(confidence=val))
        assert not any("Confidence" in i for i in issues)

def test_non_numeric_confidence_flagged():
    issues = validate_record(make_record(confidence="high"))
    assert any("Confidence" in i for i in issues)

def test_no_valid_labels_skips_label_check():
    issues = validate_record(make_record(label="anything"), valid_labels=None)
    assert not any("label" in i for i in issues)
