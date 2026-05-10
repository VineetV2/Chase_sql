from src.pair_utils import execution_cluster_key, serialize_execution


def test_serialize_execution_distinguishes_empty_results_from_errors():
    empty = serialize_execution([], None)
    errored = serialize_execution(None, "syntax error")

    assert empty["status"] == "ok"
    assert empty["is_empty"] is True
    assert empty["error"] == ""
    assert empty["preview"] == "[]"

    assert errored["status"] == "error"
    assert errored["is_empty"] is False
    assert errored["error"] == "syntax error"
    assert errored["preview"] == "[]"


def test_execution_cluster_key_separates_empty_results_and_errors():
    empty_key = execution_cluster_key([], None)
    error_key = execution_cluster_key(None, "timeout")

    assert empty_key != error_key
    assert empty_key[0] == "result"
    assert error_key == ("error", "timeout")
