"""Tests for the OS credential store (keyring) secret source.

keyring is replaced by an in-memory fake, so these never touch a real credential store.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.secret_sources.base import ErrorKind
from agent.secret_sources.keyring_store import KeyringSource
from agent.secret_sources.registry import _validate_source


@pytest.fixture
def fake_keyring(monkeypatch):
    store: dict[tuple[str, str], str] = {}
    mod = types.ModuleType("keyring")
    mod.get_password = lambda service, name: store.get((service, name))
    monkeypatch.setitem(sys.modules, "keyring", mod)
    return store


def _cfg(**overrides):
    cfg = {"enabled": True, "service": "hermes", "env": {"ANTHROPIC_API_KEY": "anthropic-api-key"}}
    cfg.update(overrides)
    return cfg


def test_reads_mapped_credentials(fake_keyring):
    fake_keyring[("hermes", "anthropic-api-key")] = "value-123"
    result = KeyringSource().fetch(_cfg(), Path("."))
    assert result.ok
    assert result.secrets == {"ANTHROPIC_API_KEY": "value-123"}


def test_missing_credential_is_a_warning_not_a_crash(fake_keyring):
    fake_keyring[("hermes", "present")] = "v"
    cfg = _cfg(env={"PRESENT": "present", "ABSENT": "absent"})
    result = KeyringSource().fetch(cfg, Path("."))
    assert result.ok
    assert result.secrets == {"PRESENT": "v"}
    assert any("absent" in w for w in result.warnings)


def test_nothing_found_is_empty_value_error(fake_keyring):
    result = KeyringSource().fetch(_cfg(), Path("."))
    assert not result.ok
    assert result.error_kind == ErrorKind.EMPTY_VALUE


def test_service_name_is_honoured(fake_keyring):
    fake_keyring[("other", "anthropic-api-key")] = "v"
    assert not KeyringSource().fetch(_cfg(), Path(".")).ok
    assert KeyringSource().fetch(_cfg(service="other"), Path(".")).secrets == {"ANTHROPIC_API_KEY": "v"}


def test_invalid_env_names_are_skipped(fake_keyring):
    fake_keyring[("hermes", "x")] = "v"
    result = KeyringSource().fetch(_cfg(env={"1BAD": "x", "GOOD": "x"}), Path("."))
    assert result.secrets == {"GOOD": "v"}
    assert any("1BAD" in w for w in result.warnings)


@pytest.mark.parametrize("cfg", [None, "nope", {"enabled": True}, {"env": {}}, {"env": "x"}])
def test_malformed_config_fails_without_raising(fake_keyring, cfg):
    result = KeyringSource().fetch(cfg, Path("."))
    assert not result.ok
    assert result.error_kind == ErrorKind.NOT_CONFIGURED


def test_missing_keyring_package_is_binary_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "keyring", None)  # import raises ImportError
    result = KeyringSource().fetch(_cfg(), Path("."))
    assert result.error_kind == ErrorKind.BINARY_MISSING


def test_backend_error_text_never_leaks(monkeypatch):
    secret_text = "backend said: secret-material-XYZ"
    mod = types.ModuleType("keyring")

    def boom(service, name):
        raise RuntimeError(secret_text)

    mod.get_password = boom
    monkeypatch.setitem(sys.modules, "keyring", mod)
    result = KeyringSource().fetch(_cfg(), Path("."))
    assert result.error_kind == ErrorKind.INTERNAL
    assert "secret-material" not in (result.error or "")


def test_source_registers_as_valid_mapped_source():
    source = KeyringSource()
    assert source.shape == "mapped"
    assert _validate_source(source) is None


def test_source_is_in_builtin_list():
    from agent.secret_sources import registry
    assert ("agent.secret_sources.keyring_store", "KeyringSource", "OS credential store") in registry._BUILTIN_SOURCES
