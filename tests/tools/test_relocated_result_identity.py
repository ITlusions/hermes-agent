"""A moved session's ordinary results are followed only to their own bytes: call ids repeat across sessions."""

import json
from pathlib import Path

import pytest

from tools.builtin.files.tool import read_file_tool
from tools.results import extract_persisted_path, maybe_persist_tool_result, write_pruned_original


def _body(who):
    return "".join(f"{who} line {i}\n" for i in range(400))


def _spill(who):
    return extract_persisted_path(maybe_persist_tool_result(_body(who), "terminal", "call_1", threshold=100))


@pytest.mark.parametrize("kind", ["ordinary", "pruned"])
def test_a_moved_result_reads_back_from_either_end(tmp_path, monkeypatch, kind):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "old"))
    pointer = _spill("mine") if kind == "ordinary" else write_pruned_original(_body("mine"), "s1", "terminal", "call_1")[0]
    (tmp_path / "old").rename(tmp_path / "new")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "new"))
    assert "mine line 0" in json.loads(read_file_tool(pointer, task_id="head"))["content"]
    tail = json.loads(read_file_tool(pointer, offset=-3, task_id="tail"))["content"]
    assert "mine line 399" in tail and "mine line 0" not in tail


def test_another_result_with_the_same_call_id_is_not_returned(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "old"))
    pointer = _spill("mine")
    Path(pointer).unlink()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "new"))
    _spill("someone else")
    page = json.loads(read_file_tool(pointer, task_id="moved"))
    assert page["expired"] is True and "someone else" not in json.dumps(page)
