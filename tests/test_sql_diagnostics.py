"""SQL diagnostics count as errors even when a wrapper reports a successful span."""
import pytest

from faultgate.checks import _is_structural_error, unrecovered_tool_error_rule
from tests.test_checks import _make_trace


@pytest.mark.parametrize("message", [
    'Binder Error: Referenced column "json_hash" not found in FROM clause!',
    "Catalog Error: Table with name customers does not exist!",
    "Parser Error: syntax error at or near FROM",
    "Conversion Error: Could not convert string to INT32",
    "Invalid Input Error: cannot parse input",
    "Constraint Error: duplicate key",
    "Permission Error: Cannot access file",
    "IO Error: Could not open file",
    "Out of Memory Error: allocation failed",
])
def test_unrecovered_sql_diagnostic(message):
    trace = _make_trace([("run_query", "{}", message)])
    trace.spans[1].status_code = 1  # OTLP OK
    assert unrecovered_tool_error_rule(trace).detected
    assert "SQL diagnostic" in unrecovered_tool_error_rule(trace).reason


def test_recovered_sql_diagnostic():
    trace = _make_trace([
        ("run_query", "{}", "Binder Error: missing column"),
        ("run_query", "{}", "Catalog Error: missing table"),
        ("run_query", "{}", "total_revenue\n215630"),
    ])
    assert not unrecovered_tool_error_rule(trace).detected


def test_unrelated_tool_success_not_recovery():
    trace = _make_trace([
        ("run_query", "{}", "Binder Error: missing column"),
        ("describe_table", "{}", "column_name\nrevenue"),
    ])
    assert unrecovered_tool_error_rule(trace).detected


@pytest.mark.parametrize("tool,result", [
    ("search", "Binder Error: article title"),
    ("read_file", "Catalog Error: example from documentation"),
    ("run_query", "comment\nBinder Error: this is data"),
    ("run_query", "error_count\n25"),
    ("run_query", "Binder Error:"),
    ("run_query", '{"rows":[{"comment":"Binder Error: example"}]}'),
])
def test_normal_data_not_mistaken_for_error(tool, result):
    assert not _is_structural_error(result, tool)[0]
    assert not unrecovered_tool_error_rule(_make_trace([(tool, "{}", result)])).detected
