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


def test_all_valid_dataset():
    records = [make_record(id="1", confidence=0.9), make_record(id="2", confidence=0.8), make_record(id="3", confidence=0.7)]
    report = check_dataset(records, VALID_LABELS)
    assert report.passed
    assert report.valid_records == 3

def test_completeness_rate_full():
    records = [make_record(id=str(i)) for i in range(5)]
    assert check_dataset(records).completeness_rate == 1.0

def test_completeness_rate_partial():
    records = [make_record(id="1"), {"id": "2", "text": "", "label": "factual", "annotator_id": "ann_01"}]
    assert check_dataset(records).completeness_rate < 1.0

def test_duplicate_ids_detected():
    records = [make_record(id="1"), make_record(id="1", text="duplicate")]
    assert "1" in check_dataset(records).duplicate_ids

def test_no_duplicate_ids():
    records = [make_record(id=str(i)) for i in range(5)]
    assert check_dataset(records).duplicate_ids == []

def test_label_distribution_tracked():
    records = [make_record(id="1", label="factual"), make_record(id="2", label="opinion"), make_record(id="3", label="factual")]
    report = check_dataset(records)
    assert report.label_distribution["factual"] == 2
    assert report.label_distribution["opinion"] == 1

def test_annotator_stats_tracked():
    records = [make_record(id="1", annotator_id="ann_01"), make_record(id="2", annotator_id="ann_01"), make_record(id="3", annotator_id="ann_02")]
    report = check_dataset(records)
    assert report.annotator_stats["ann_01"] == 2
    assert report.annotator_stats["ann_02"] == 1

def test_low_confidence_counted():
    records = [make_record(id="1", confidence=0.3), make_record(id="2", confidence=0.5), make_record(id="3", confidence=0.9)]
    assert check_dataset(records, low_confidence_threshold=0.6).low_confidence_count == 2

def test_empty_dataset():
    report = check_dataset([])
    assert report.total_records == 0
    assert report.completeness_rate == 0.0
    assert report.passed

def test_to_dict_structure():
    d = check_dataset([make_record()]).to_dict()
    for key in ["total_records", "valid_records", "completeness_rate", "passed", "issue_count", "label_distribution", "annotator_stats"]:
        assert key in d
