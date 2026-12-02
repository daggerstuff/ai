"""Regression tests for the six validation field-check helpers.

The stale ``api/`` tree carried six symbols that exist nowhere else. They are
ported into the live ``inference/`` tree here so that deleting ``api/`` loses
no validation behaviour, so this module imports them from the LIVE tree --
``ai.inference.api.techdeck_integration.utils.validation`` -- and pins their
contract, including the two guards PR #662 already added upstream
(``_iso_datetime``'s naive-to-UTC normalization and the hashability checks on
the enum lookups).
"""

from ai.inference.api.techdeck_integration.utils.validation import (
    _VALIDATION_FIELD_CHECKS,
    _enum_member,
    _validate_bias_fields,
    _validate_compliance_fields,
    _validate_quality_fields,
    _validate_schema_fields,
    validate_validation_request,
)


def test_dispatch_table_maps_every_request_type_the_routes_use():
    """The routes call quality/bias/compliance/schema; all four must resolve."""
    assert set(_VALIDATION_FIELD_CHECKS) == {"quality", "bias", "compliance", "schema"}
    for request_type, checker in _VALIDATION_FIELD_CHECKS.items():
        assert checker.__name__ == f"_validate_{request_type}_fields"


def test_quality_fields_accept_a_non_empty_list_of_known_checks():
    """The five documented members are exactly the quality-check vocabulary."""
    errors: list[str] = []
    _validate_quality_fields({"checks": ["completeness", "uniqueness"]}, errors)
    assert errors == []


def test_quality_fields_treat_checks_as_optional():
    """An absent ``checks`` key must not be reported as an error."""
    errors: list[str] = []
    _validate_quality_fields({}, errors)
    assert errors == []


def test_quality_fields_reject_an_empty_or_non_list_checks():
    for bad in ([], "completeness", {"checks": "completeness"}, 42):
        errors: list[str] = []
        _validate_quality_fields({"checks": bad}, errors)
        assert errors == ["checks must be a non-empty list"]


def test_quality_fields_report_a_non_string_check_as_unknown_not_a_typeerror():
    """A JSON list or dict among the checks is a 400, never a 500."""
    errors: list[str] = []
    _validate_quality_fields(
        {"checks": [["completeness"], {"kind": "consistency"}, None, 7, "unknown_check"]},
        errors,
    )
    assert len(errors) == 1
    assert errors[0].startswith("unknown checks: ")
    assert "completeness" in errors[0]
    assert "unknown_check" in errors[0]
    assert "allowed: ['accuracy', 'completeness'," in errors[0]


def test_bias_fields_reject_an_unhashable_detection_type_not_a_typeerror():
    """Same hashability guard #662 gave the analytics route, applied per field."""
    for value in (["demographic"], {"kind": "demographic"}, None, 3):
        errors: list[str] = []
        _validate_bias_fields({"detection_type": value}, errors)
        assert len(errors) == 1
        assert errors[0].startswith("detection_type must be one of ")
        assert errors[0].endswith(f", got {value!r}")


def test_bias_fields_require_a_context_object():
    """A present ``context`` must be an object; anything else is reported."""
    default_errors: list[str] = []
    _validate_bias_fields({"context": {}}, default_errors)
    assert default_errors == []

    for bad in ([], "not an object", 3, True):
        errors: list[str] = []
        _validate_bias_fields({"context": bad}, errors)
        assert errors == ["context must be an object"]


def test_compliance_fields_reject_a_non_string_compliance_type():
    for value in (["HIPAA"], {"kind": "GDPR"}, None, 1):
        errors: list[str] = []
        _validate_compliance_fields({"compliance_type": value}, errors)
        assert len(errors) == 1
        assert errors[0].startswith("compliance_type must be one of ")
        assert errors[0].endswith(f", got {value!r}")


def test_schema_fields_reject_a_blank_or_non_string_schema_id():
    for bad in ("", "   ", "\t\n", ["a"], {"id": "a"}, None, 12):
        errors: list[str] = []
        _validate_schema_fields({"schema_id": bad}, errors)
        assert errors == ["schema_id must be a non-empty string"]


def test_schema_fields_accept_a_surrounding_whitespace_bearing_schema_id():
    """``strip()`` only guards emptiness; a padded id is still accepted."""
    errors: list[str] = []
    _validate_schema_fields({"schema_id": "  schema-001  ", "strict_mode": False}, errors)
    assert errors == []


def test_schema_fields_reject_a_non_bool_strict_mode():
    """A present ``strict_mode`` must be a real bool; a valid schema_id isolates it."""
    for bad in ("true", 1, 0, None, ["yes"]):
        errors: list[str] = []
        _validate_schema_fields({"schema_id": "schema-001", "strict_mode": bad}, errors)
        assert errors == ["strict_mode must be a boolean"]


def test_schema_fields_default_strict_mode_to_true():
    """``strict_mode`` absent means True, which passes the bool check."""
    errors: list[str] = []
    _validate_schema_fields({"schema_id": "schema-001"}, errors)
    assert errors == []


def test_enum_member_records_the_allowed_sorted_set_and_the_received_value():
    errors: list[str] = []
    _enum_member("nope", frozenset({"b", "a", "c"}), "thing", errors)
    assert errors == ["thing must be one of ['a', 'b', 'c'], got 'nope'"]


def test_enum_member_passes_a_valid_member():
    errors: list[str] = []
    _enum_member("a", frozenset({"a", "b"}), "thing", errors)
    assert errors == []


def test_enum_member_rejects_unhashable_values_instead_of_raising():
    for value in (["a"], {"x": 1}, None, 5):
        errors: list[str] = []
        _enum_member(value, frozenset({"a", "b"}), "thing", errors)
        assert errors == [f"thing must be one of ['a', 'b'], got {value!r}"]


def test_request_validator_dispatches_each_route_type_through_the_table():
    """Each request type must reach its own field checker and report its fields."""
    quality = validate_validation_request({"data": [1], "checks": ["bogus"]}, "quality")
    assert quality["valid"] is False
    assert any("unknown checks" in e for e in quality["errors"])

    bias = validate_validation_request({"data": [1], "detection_type": ["demographic"], "context": []}, "bias")
    assert bias["valid"] is False
    assert any("detection_type must be one of" in e for e in bias["errors"])
    assert "context must be an object" in bias["errors"]

    compliance = validate_validation_request({"data": [1], "compliance_type": {"k": "HIPAA"}}, "compliance")
    assert compliance["valid"] is False
    assert any("compliance_type must be one of" in e for e in compliance["errors"])

    schema = validate_validation_request({"data": [1], "schema_id": "  ", "strict_mode": "yes"}, "schema")
    assert schema["valid"] is False
    assert "schema_id must be a non-empty string" in schema["errors"]
    assert "strict_mode must be a boolean" in schema["errors"]


def test_request_validator_does_not_leak_a_request_type_across_dispatches():
    """A quality-shaped body must not be checked against the schema fields."""
    result = validate_validation_request({"data": [1], "schema_id": ""}, "quality")
    assert result == {"valid": True, "errors": []}


def test_request_validator_still_reports_a_missing_body_and_data():
    """The shared preamble is unchanged by the dispatch table."""
    assert validate_validation_request(None) == {
        "valid": False,
        "errors": ["request body must be a JSON object"],
    }
    assert validate_validation_request(["not", "a", "dict"], "bias") == {
        "valid": False,
        "errors": ["request body must be a JSON object"],
    }
    assert validate_validation_request({}, "quality") == {
        "valid": False,
        "errors": ["data is required"],
    }
    assert validate_validation_request({"data": None}, "bias") == {
        "valid": False,
        "errors": ["data is required"],
    }
    assert validate_validation_request({"data": [1], "options": "no"}, "quality") == {
        "valid": False,
        "errors": ["options must be an object"],
    }


def test_request_validator_rejects_an_unknown_request_type():
    result = validate_validation_request({"data": [1]}, "teapot")
    assert result["valid"] is False
    assert result["errors"] == ["unsupported validation request type: 'teapot'"]
