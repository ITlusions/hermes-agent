"""Regression for #156164 item 4: an archive the stub names must be durable.

A pruned original the store has not seen yet is the ONLY copy of that tool result, so the file
has to reach the disk before the stub pointing at it is committed. An unpaired surrogate has no
UTF-8 form: it is stored as ``?`` and the rest of the result is kept.
"""
import json
import os

import pytest

from tools.builtin.files.tool import read_file_tool
from tools.results import (
    _write_to_spillover, extract_persisted_path, maybe_persist_tool_result, write_pruned_original)


def test_written_archive_is_fsynced_before_the_stub_can_name_it(tmp_path, monkeypatch):
    """Every archive write reaches the platform's fsync, not just the page cache."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    synced = []
    real_fsync = os.fsync

    def spy(fd):
        synced.append(fd)
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy)
    path = _write_to_spillover("payload that must survive a crash", "durable.txt")

    assert path is not None
    assert len(synced) == 1, "the archive write must fsync exactly once before being returned"


@pytest.mark.parametrize("bad", ["\ud83d", "\udc00", "\udcff"])
@pytest.mark.parametrize("kind", ["ordinary", "pruned"])
def test_one_malformed_character_does_not_cost_the_rest_of_the_result(tmp_path, monkeypatch, kind, bad):
    """An unpaired surrogate is stored as ``?``; every other character is kept and the pointer opens."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    text = "".join(f"row {i} é\n" for i in range(400)) + f"before{bad}after\n"

    if kind == "ordinary":
        path = extract_persisted_path(maybe_persist_tool_result(text, "web_extract", "call_1", threshold=100))
    else:
        path = write_pruned_original(text, "s1", "web_extract", "call_1")[0]

    assert open(path, "rb").read() == text.replace(bad, "?").encode("utf-8")
    assert "before?after" in json.loads(read_file_tool(path, offset=-1))["content"]


def test_a_normal_archive_holds_the_exact_bytes_it_was_handed(tmp_path, monkeypatch):
    """The happy path still stores the input byte for byte (including multi-byte text)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    content = "中文 and emoji \N{ROCKET} plus a lone tab\there\n"

    path = _write_to_spillover(content, "exact.txt")

    assert path is not None
    assert (tmp_path / "cache" / "spillover" / "exact.txt").read_bytes() == content.encode("utf-8")