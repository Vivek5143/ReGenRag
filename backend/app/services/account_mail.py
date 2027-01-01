"""Delivery for one-time account links. Never include mail content in logs."""

import smtplib
import ssl
from email.message import EmailMessage
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from email_validator import EmailNotValidError, validate_email

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)
LOCAL_MAIL = Path(__file__).resolve().parents[2] / ".local-mail"


def normalize_email(address: str) -> str:
    try:
        parsed = validate_email(address.strip(), check_deliverability=False, allow_smtputf8=False)
    except EmailNotValidError:
        raise ValueError("Enter a valid email address.") from None
    if not parsed.ascii_email or len(parsed.ascii_email) > 254:
        raise ValueError("Enter a valid email address.")
    return parsed.ascii_email.lower()


def validate_configuration() -> None:
    origins = settings.backend_cors_origins
    if not origins:
        raise RuntimeError("Set the public app origin first in BACKEND_CORS_ORIGINS.")
    try:
        url = urlsplit(origins[0])
        if url.port == 0:
            raise ValueError
    except ValueError:
        raise RuntimeError("Set a valid app origin in BACKEND_CORS_ORIGINS.") from None
    loopback = url.hostname in {"localhost", "127.0.0.1", "::1"}
    if (not url.hostname or url.username is not None or "*" in url.netloc
            or any(char.isspace() for char in origins[0]) or url.netloc.endswith(":")
            or origins[0] != f"{url.scheme}://{url.netloc}"
            or (url.scheme != "https" and not (loopback and url.scheme == "http"
                                               and settings.app_env != "production"))):
        raise RuntimeError("Set a trusted HTTPS app origin in BACKEND_CORS_ORIGINS.")
    if not settings.smtp_host:
        if settings.app_env == "development" and loopback:
            return
        raise RuntimeError("Set SMTP_HOST to send verification and recovery emails.")
    try:
        ip_address(settings.smtp_host)
    except ValueError:
        if any(not label or len(label) > 63 or label.startswith("-") or label.endswith("-")
               or not label.replace("-", "").isalnum() for label in settings.smtp_host.split(".")):
            raise RuntimeError("Set SMTP_HOST to a mail hostname or IP address without a port.") from None
    if not settings.smtp_username.strip() or not settings.smtp_password.strip() or not settings.smtp_from.strip():
        raise RuntimeError("Set SMTP_USERNAME, SMTP_PASSWORD and SMTP_FROM.")
    try:
        normalize_email(settings.smtp_from)
    except ValueError:
        raise RuntimeError("Set SMTP_FROM to a single valid sender address.") from None


def deliver(recipient: str, subject: str, body: str) -> None:
    """Run in a background thread, after the generic HTTP response."""
    try:
        if not settings.smtp_host:
            if settings.app_env != "development":
                raise RuntimeError("Missing SMTP configuration")
            LOCAL_MAIL.mkdir(mode=0o700, exist_ok=True)
            path = LOCAL_MAIL / f"{uuid4().hex}.txt"
            with path.open("x", encoding="utf-8") as output:
                output.write(f"To: {recipient}\nSubject: {subject}\n\n{body}\n")
            return
        message = EmailMessage()
        message["From"] = settings.smtp_from
        message["To"] = recipient
        message["Subject"] = subject
        message.set_content(body)
        context = ssl.create_default_context()
        args = (settings.smtp_host, settings.smtp_port)
        smtp: smtplib.SMTP
        if settings.smtp_port == 465:
            smtp = smtplib.SMTP_SSL(*args, timeout=12, context=context)
        else:
            smtp = smtplib.SMTP(*args, timeout=12)
        with smtp as connection:
            if settings.smtp_port != 465:
                connection.starttls(context=context)
            connection.login(settings.smtp_username, settings.smtp_password)
            connection.send_message(message)
    except Exception as exc:
        logger.error("account_mail_failed error_type=%s", type(exc).__name__)
