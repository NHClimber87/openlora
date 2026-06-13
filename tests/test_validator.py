"""Network-free unit tests for the manifest validator pure functions."""

from openlora.validator import (
    find_composition_conflicts,
    ranges_overlap,
    validate_adapter,
)


def test_validate_adapter_ok():
    assert validate_adapter({"status": "trained", "base_model": "x"}) == []


def test_validate_adapter_missing_required():
    errors = validate_adapter({"status": "trained"})
    assert any("base_model" in e for e in errors)


def test_validate_adapter_type_mismatch():
    errors = validate_adapter({"status": 1, "base_model": "x"})
    assert any("status" in e and "expected str" in e for e in errors)


def test_validate_adapter_bad_rank():
    errors = validate_adapter({"status": "t", "base_model": "x", "rank": 0})
    assert any("rank" in e for e in errors)


def test_validate_adapter_bad_layer_range_order():
    errors = validate_adapter(
        {"status": "t", "base_model": "x", "target_layer_range": [20, 5]}
    )
    assert any("start" in e and "end" in e for e in errors)


def test_validate_adapter_empty_target_modules():
    errors = validate_adapter({"status": "t", "base_model": "x", "target_modules": []})
    assert any("target_modules" in e for e in errors)


def test_ranges_overlap():
    assert ranges_overlap((0, 15), (10, 20)) is True
    assert ranges_overlap((0, 15), (16, 31)) is False
    assert ranges_overlap((0, 15), (15, 31)) is True  # touching counts as overlap


def test_find_composition_conflicts_disjoint():
    adapters = {
        "a": {"target_layer_range": [0, 15]},
        "b": {"target_layer_range": [16, 31]},
    }
    assert find_composition_conflicts(adapters) == []


def test_find_composition_conflicts_overlap():
    adapters = {
        "a": {"target_layer_range": [0, 20]},
        "b": {"target_layer_range": [10, 31]},
    }
    conflicts = find_composition_conflicts(adapters)
    assert len(conflicts) == 1
    names = {conflicts[0][0], conflicts[0][1]}
    assert names == {"a", "b"}


def test_find_composition_conflicts_ignores_unranged():
    adapters = {"a": {"status": "trained"}, "b": {"target_layer_range": [0, 5]}}
    assert find_composition_conflicts(adapters) == []
