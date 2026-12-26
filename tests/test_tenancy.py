import json

import pytest
from fastapi import HTTPException

from stateful_agent.tenancy import load_tenant_keys, resolve_tenant


def test_valid_tenant_key_mapping(monkeypatch):
    expected = {"a" * 32: "tenant_a"}
    monkeypatch.setenv("TENANT_API_KEYS", json.dumps(expected))
    assert load_tenant_keys() == expected


@pytest.mark.parametrize("raw", ["not-json", "[]", '{"short":"tenant"}', '{"' + "a" * 32 + '":""}'])
def test_invalid_tenant_key_configuration(raw, monkeypatch):
    monkeypatch.setenv("TENANT_API_KEYS", raw)
    with pytest.raises(RuntimeError):
        load_tenant_keys()


def test_bearer_key_resolves_tenant(monkeypatch):
    monkeypatch.setenv("TENANT_API_KEYS", json.dumps({"a" * 32: "tenant_a"}))
    assert resolve_tenant("Bearer " + "a" * 32) == "tenant_a"
    with pytest.raises(HTTPException):
        resolve_tenant("Bearer " + "b" * 32)


def test_missing_bearer_is_rejected():
    with pytest.raises(HTTPException):
        resolve_tenant(None)
