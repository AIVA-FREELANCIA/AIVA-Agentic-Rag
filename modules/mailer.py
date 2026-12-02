# modules/mailer.py
"""
Send email over SMTP (works with AWS SES SMTP, Gmail app passwords, any provider).

Environment:
  AIVA_SMTP_HOST   e.g. email-smtp.ap-south-1.amazonaws.com
  AIVA_SMTP_PORT   587 (STARTTLS, default) or 465 (SSL)
  AIVA_SMTP_USER / AIVA_SMTP_PASS
  AIVA_MAIL_FROM   sender address, e.g. "AIVA <no-reply@aivafreelancia.in>"
Without host, from-address and credentials, is_configured() is False and nothing is sent.
"""

import logging
import os
import smtplib
import ssl
from email.message import EmailMessage

logger = logging.getLogger(__name__)


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def is_configured() -> bool:
    return all(_env(n) for n in ("AIVA_SMTP_HOST", "AIVA_SMTP_USER", "AIVA_SMTP_PASS", "AIVA_MAIL_FROM"))


def send(to: str, subject: str, body: str) -> bool:
    """Returns True when the provider accepted the message."""
    if not is_configured():
        return False
    msg = EmailMessage()
    msg["From"] = _env("AIVA_MAIL_FROM")
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body)
    host, port = _env("AIVA_SMTP_HOST"), int(_env("AIVA_SMTP_PORT") or 587)
    try:
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=15, context=ssl.create_default_context()) as s:
                s.login(_env("AIVA_SMTP_USER"), _env("AIVA_SMTP_PASS"))
                s.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=15) as s:
                s.starttls(context=ssl.create_default_context())
                s.login(_env("AIVA_SMTP_USER"), _env("AIVA_SMTP_PASS"))
                s.send_message(msg)
        return True
    except Exception as e:
        logger.error("Email send failed: %s", e)
        return False
