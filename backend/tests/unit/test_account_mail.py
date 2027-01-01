"""Never send live transactional email from tests."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.core.config import settings
from app.services import account_mail


@pytest.mark.parametrize("port", [465, 587])
def test_encrypted_smtp(monkeypatch: pytest.MonkeyPatch, port: int) -> None:
    transport = MagicMock()
    connection = transport.return_value.__enter__.return_value
    monkeypatch.setattr(account_mail.smtplib, "SMTP_SSL" if port == 465 else "SMTP", transport)
    monkeypatch.setattr(settings, "smtp_port", port)
    monkeypatch.setattr(settings, "smtp_host", "smtp.example.com")
    monkeypatch.setattr(settings, "smtp_username", "fixture")
    monkeypatch.setattr(settings, "smtp_password", "fixture")
    monkeypatch.setattr(settings, "smtp_from", "accounts@example.com")
    account_mail.deliver("user@example.com", "Subject", "Test body")
    if port == 465:
        assert transport.call_args.kwargs["context"].check_hostname
        connection.starttls.assert_not_called()
    else:
        assert connection.starttls.call_args.kwargs["context"].check_hostname
        assert connection.method_calls[0][0] == "starttls"
    connection.login.assert_called_once_with("fixture", "fixture")
    message = connection.send_message.call_args.args[0]
    assert str(message["To"]) == "user@example.com"
    assert "Test body" in message.get_content()


def test_development_mail_never_written_in_production(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(account_mail, "LOCAL_MAIL", tmp_path)
    monkeypatch.setattr(settings, "smtp_host", "")
    monkeypatch.setattr(settings, "app_env", "production")
    account_mail.deliver("user@example.com", "Subject", "Test body")
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(settings, "app_env", "development")
    account_mail.deliver("user@example.com", "Subject", "Test body")
    assert "Test body" in next(tmp_path.iterdir()).read_text(encoding="utf-8")


@pytest.mark.parametrize(("field", "invalid", "error"), [
    ("backend_cors_origins", [], "origin"),
    ("backend_cors_origins", ["https://app.example.com/"], "origin"),
    ("backend_cors_origins", ["https://app.example.com:bad"], "origin"),
    ("backend_cors_origins", ["https://app.example.com/private"], "origin"),
    ("smtp_host", "  ", "SMTP_HOST"),
    ("smtp_host", "https://smtp.example.com", "SMTP_HOST"),
    ("smtp_username", "", "SMTP_USERNAME"),
    ("smtp_password", "", "SMTP_PASSWORD"),
    ("smtp_from", "", "SMTP_FROM"),
    ("smtp_from", "invalid", "SMTP_FROM"),
])
def test_production_mail_settings(monkeypatch: pytest.MonkeyPatch, field: str, invalid: object, error: str) -> None:
    monkeypatch.setattr(settings, "app_env", "production")
    monkeypatch.setattr(settings, "backend_cors_origins", ["https://app.example.com"])
    monkeypatch.setattr(settings, "smtp_host", "smtp.example.com")
    monkeypatch.setattr(settings, "smtp_username", "fixture")
    monkeypatch.setattr(settings, "smtp_password", "fixture")
    monkeypatch.setattr(settings, "smtp_from", "accounts@example.com")
    account_mail.validate_configuration()
    monkeypatch.setattr(settings, field, invalid)
    with pytest.raises(RuntimeError, match=error):
        account_mail.validate_configuration()
