import logging

import pytest

from tribunal.errors import ConfigurationError
from tribunal.logging_setup import RedactingFilter
from tribunal.settings import load_settings

REQUIRED = ("APP_PROFILE", "DATABASE_URL", "RUNTIME_CONFIG", "AUTH_MODE", "STORAGE_BACKEND", "SIGNING_SECRET")


def problems_of(**env):
    with pytest.raises(ConfigurationError) as exc:
        load_settings()
    return exc.value.problems


def test_missing_settings_named(monkeypatch):
    for name in REQUIRED:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("TRIBUNAL_ENV_FILE", raising=False)
    problems = problems_of()
    for name in REQUIRED:
        assert f"{name} is required but not set" in problems


def test_hosted_profile_rejects_dev_auth(test_env, monkeypatch):
    monkeypatch.setenv("APP_PROFILE", "staging")
    assert "AUTH_MODE must be 'oidc' for the staging profile" in problems_of()


def test_wildcard_origin_rejected(test_env, monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "*")
    assert "ALLOWED_ORIGINS must list explicit origins; '*' is not accepted" in problems_of()


def test_short_signing_secret(test_env, monkeypatch):
    monkeypatch.setenv("SIGNING_SECRET", "short")
    assert "SIGNING_SECRET must be at least 32 characters" in problems_of()


def test_test_profile_loads(settings):
    assert settings.app_profile == "test" and not settings.is_hosted


def test_redacting_filter_hides_secret():
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "key=supersecretvalue", None, None)
    RedactingFilter(["supersecretvalue"]).filter(record)
    assert record.getMessage() == "key=[REDACTED]"


def test_hosted_profile_requires_service_mode(test_env, monkeypatch):
    monkeypatch.setenv("APP_PROFILE", "staging")
    monkeypatch.setenv("VERIFIER_MODE", "subprocess")
    problems = problems_of()
    assert any("VERIFIER_MODE" in p for p in problems)
    monkeypatch.setenv("VERIFIER_MODE", "service")
    problems = problems_of()
    assert not any("must be 'service'" in p for p in problems) and any("VERIFIER_URL" in p for p in problems)


def test_service_mode_needs_url_on_every_profile(test_env, monkeypatch):
    monkeypatch.setenv("VERIFIER_MODE", "service")
    assert "VERIFIER_URL is required when VERIFIER_MODE is 'service'" in problems_of()


def test_hosted_service_mode_needs_token(test_env, monkeypatch):
    rule = "VERIFIER_TOKEN is required when VERIFIER_MODE is 'service' on hosted profiles"
    monkeypatch.setenv("VERIFIER_MODE", "service")
    monkeypatch.setenv("VERIFIER_URL", "https://gateway.example/internal/verify")
    assert load_settings().verifier_token is None  # local and test profiles may call an open local service
    monkeypatch.setenv("APP_PROFILE", "staging")
    assert rule in problems_of()
    monkeypatch.setenv("VERIFIER_TOKEN", "")
    assert rule in problems_of()
    monkeypatch.setenv("VERIFIER_TOKEN", "t" * 40)
    assert not any("VERIFIER_TOKEN" in p for p in problems_of())


def test_verifier_token_is_redacted(test_env, monkeypatch):
    monkeypatch.setenv("VERIFIER_TOKEN", "verifier-token-value")
    assert "verifier-token-value" in load_settings().secret_values()


def test_host_default_by_profile(test_env, monkeypatch):
    assert load_settings().host == "127.0.0.1"
    monkeypatch.setenv("HOST", "10.1.2.3")
    assert load_settings().host == "10.1.2.3"
    monkeypatch.delenv("HOST")
    monkeypatch.setenv("APP_PROFILE", "staging")
    from tribunal.settings import Settings
    assert Settings(_env_file=None).host == "0.0.0.0"


def test_database_password_is_a_secret(test_env, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:dbpassword123@h/db")
    assert "dbpassword123" in load_settings().secret_values()


def test_short_dispatch_token(test_env, monkeypatch):
    monkeypatch.setenv("INTERNAL_DISPATCH_TOKEN", "short")
    assert "INTERNAL_DISPATCH_TOKEN must be at least 32 characters" in problems_of()
    monkeypatch.setenv("INTERNAL_DISPATCH_TOKEN", "")
    assert load_settings().internal_dispatch_token.get_secret_value() == ""


RULE_S3 = "STORAGE_BACKEND must be 's3' on hosted profiles (container disk is temporary)"


def test_hosted_local_storage_needs_persistent_flag(test_env, monkeypatch):
    monkeypatch.setenv("APP_PROFILE", "staging")
    assert RULE_S3 in problems_of()


def test_hosted_local_storage_allowed_when_persistent(test_env, monkeypatch):
    monkeypatch.setenv("APP_PROFILE", "staging")
    monkeypatch.setenv("STORAGE_LOCAL_PERSISTENT", "true")
    assert RULE_S3 not in problems_of()


def test_serve_frontend_dir_must_hold_index(test_env, monkeypatch):
    monkeypatch.setenv("SERVE_FRONTEND_DIR", str(test_env["tmp"]))
    assert "SERVE_FRONTEND_DIR must contain index.html" in problems_of()
