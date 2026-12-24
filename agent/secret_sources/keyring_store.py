"""OS credential store secret source (Windows Credential Manager, macOS Keychain, Linux Secret Service).

Maps env-var names to credentials stored with the ``keyring`` package, so API keys do not have to
sit in ``~/.hermes/.env``. Config::

    secrets:
      keyring:
        enabled: true
        service: hermes          # keyring service name (default "hermes")
        env:                     # ENV_VAR -> credential name within that service
          ANTHROPIC_API_KEY: anthropic-api-key

Store a value once, interactively, so it never lands in shell history::

    python -c "import keyring, getpass; keyring.set_password('hermes', 'anthropic-api-key', getpass.getpass())"

Read-only and fetched once per process at startup. Never raises or prompts; failures go into
``FetchResult.error`` without the backend's error text, which can carry credential material.
"""

from __future__ import annotations

import re
from pathlib import Path

from agent.secret_sources.base import ErrorKind, FetchResult, SecretSource

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
DEFAULT_SERVICE = "hermes"


class KeyringSource(SecretSource):
    """OS credential store as a registered **mapped** source (explicit VAR -> credential bindings)."""

    name = "keyring"
    label = "OS credential store"
    shape = "mapped"
    # A value the user explicitly stored in the OS store wins over a stale .env line only when they
    # opt in; by default an existing .env or shell value is kept.
    override_existing_default = False
    remediation_hints = {
        ErrorKind.NOT_CONFIGURED: "Set secrets.keyring.env in config.yaml to a map of ENV_VAR: credential-name.",
        ErrorKind.BINARY_MISSING: "Install the keyring package in the Hermes environment (pip install keyring).",
        ErrorKind.EMPTY_VALUE: "Store the missing credential with keyring.set_password(service, name, value).",
        ErrorKind.INTERNAL: "Check that the OS credential store is unlocked and reachable.",
    }

    def config_schema(self) -> dict:
        return {
            "enabled": {"description": "Master switch", "default": False},
            "service": {"description": "keyring service name", "default": DEFAULT_SERVICE},
            "env": {"description": "Map of ENV_VAR -> credential name", "default": {}},
            "override_existing": {"description": "Stored values overwrite .env/shell values", "default": False},
        }

    def fetch(self, cfg: dict, home_path: Path) -> FetchResult:
        result = FetchResult()
        if not isinstance(cfg, dict):
            return result.fail("secrets.keyring must be a mapping", ErrorKind.NOT_CONFIGURED)
        mapping = cfg.get("env")
        if not isinstance(mapping, dict) or not mapping:
            return result.fail("secrets.keyring.env is empty. Add ENV_VAR: credential-name entries.",
                               ErrorKind.NOT_CONFIGURED)
        service = str(cfg.get("service") or DEFAULT_SERVICE)

        try:
            import keyring
        except ImportError:
            return result.fail("keyring is not installed", ErrorKind.BINARY_MISSING)

        for env_name, cred_name in mapping.items():
            env_name, cred_name = str(env_name), str(cred_name)
            if not _ENV_NAME_RE.match(env_name):
                result.warnings.append(f"skipped invalid env name {env_name!r}")
                continue
            try:
                value = keyring.get_password(service, cred_name)
            except Exception:
                return result.fail(f"credential store read failed for service {service!r}", ErrorKind.INTERNAL)
            if value:
                result.secrets[env_name] = value
            else:
                result.warnings.append(f"no credential {cred_name!r} in service {service!r} for {env_name}")

        if not result.secrets:
            return result.fail("no requested credentials found in the credential store", ErrorKind.EMPTY_VALUE)
        return result
