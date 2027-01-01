"""Unit tests for dual-URL Neon database configuration and safety guards."""

from __future__ import annotations

import runpy
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sqlalchemy.pool import NullPool, QueuePool

from app.core.config import Settings, settings
from app.db import database
from tests import conftest as test_conftest

ALEMBIC_ENV = Path(__file__).resolve().parents[2] / "alembic" / "env.py"


def test_direct_database_url_fallback_and_repr_hides_credentials():
    base = "postgresql://user:secret_app_pw@localhost:5432/regenrag"
    direct = "postgresql://user:secret_direct_pw@db.example.com:5432/regenrag"

    cfg_default = Settings(_env_file=None, database_url=base)
    assert cfg_default.database_url_unpooled == ""
    assert cfg_default.direct_database_url == base
    assert "secret_app_pw" not in repr(cfg_default)

    cfg_override = Settings(_env_file=None, database_url=base, database_url_unpooled=direct)
    assert cfg_override.direct_database_url == direct
    assert "secret_app_pw" not in repr(cfg_override)
    assert "secret_direct_pw" not in repr(cfg_override)


def test_make_engine_sets_neon_safe_pool_and_timeout(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, object] = {}

    def fake_create_engine(url: str, **kwargs: object) -> object:
        captured["url"] = url
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(database, "create_engine", fake_create_engine)
    fake_url = "postgresql://user:pass@localhost:5432/regenrag"
    database.make_engine(fake_url)

    assert captured["url"] == fake_url
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["poolclass"] is QueuePool
    assert kwargs["pool_size"] == 5
    assert kwargs["max_overflow"] == 10
    assert kwargs["pool_pre_ping"] is True
    assert kwargs["pool_recycle"] == 300
    assert kwargs["connect_args"] == {"connect_timeout": 10}
    assert kwargs["hide_parameters"] is True


@pytest.mark.parametrize(
    ("app_url", "unpooled_url", "expected"),
    [
        ("postgresql://u:p@localhost:5432/app", "", "postgresql://u:p@localhost:5432/app"),
        (
            "postgresql://u:p@ep-pooler.example.com/neondb",
            "postgresql://u:p@ep-direct.example.com/neondb",
            "postgresql://u:p@ep-direct.example.com/neondb",
        ),
    ],
)
@pytest.mark.parametrize("offline", [True, False])
def test_alembic_env_uses_direct_database_url(
    monkeypatch: pytest.MonkeyPatch,
    app_url: str,
    unpooled_url: str,
    expected: str,
    offline: bool,
):
    import alembic
    import sqlalchemy

    fake_ctx = MagicMock()
    fake_ctx.config.config_file_name = None
    fake_ctx.config.config_ini_section = "alembic"
    fake_ctx.config.get_section.return_value = {}
    fake_ctx.is_offline_mode.return_value = offline
    fake_ctx.begin_transaction.return_value.__enter__.return_value = None

    fake_connectable = MagicMock()
    fake_connectable.connect.return_value.__enter__.return_value = MagicMock()
    fake_engine_from_config = MagicMock(return_value=fake_connectable)

    monkeypatch.setattr(settings, "database_url", app_url)
    monkeypatch.setattr(settings, "database_url_unpooled", unpooled_url)
    monkeypatch.setattr(alembic, "context", fake_ctx)
    monkeypatch.setattr(sqlalchemy, "engine_from_config", fake_engine_from_config)

    runpy.run_path(str(ALEMBIC_ENV))

    if offline:
        assert fake_ctx.configure.call_args.kwargs["url"] == expected
        fake_engine_from_config.assert_not_called()
    else:
        call_cfg = fake_engine_from_config.call_args.args[0]
        assert call_cfg["sqlalchemy.url"] == expected
        assert fake_engine_from_config.call_args.kwargs["poolclass"] is NullPool


def test_conftest_preserves_local_urls_and_guards_neon(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ALLOW_REMOTE_TEST_DB", raising=False)

    # Local derivation preserved.
    monkeypatch.setattr(settings, "test_database_url", "")
    monkeypatch.setattr(settings, "database_url", "postgresql+psycopg2://postgres:pw@localhost:5434/regenrag")
    assert test_conftest._resolve_test_url().endswith("/regenrag_test")

    # Explicit local TEST_DATABASE_URL preserved.
    monkeypatch.setattr(settings, "test_database_url", "postgresql+psycopg2://postgres:pw@localhost:5434/custom_test")
    assert test_conftest._resolve_test_url().endswith("/custom_test")

    # Implicit derivation from Neon DATABASE_URL is rejected without leaking credentials.
    neon_secret = "never_leak_this_pw"
    monkeypatch.setattr(settings, "test_database_url", "")
    monkeypatch.setattr(settings, "database_url", f"postgresql://neondb_owner:{neon_secret}@ep-x.aws.neon.tech/neondb")
    with pytest.raises(pytest.fail.Exception, match="Neon DATABASE_URL") as exc_implicit:
        test_conftest._resolve_test_url()
    assert neon_secret not in str(exc_implicit.value)

    # Explicit Neon TEST_DATABASE_URL is rejected unless opted in.
    neon_test_url = f"postgresql://neondb_owner:{neon_secret}@ep-test.aws.neon.tech/neondb"
    monkeypatch.setattr(settings, "test_database_url", neon_test_url)
    with pytest.raises(pytest.fail.Exception, match="ALLOW_REMOTE_TEST_DB=1") as exc_explicit:
        test_conftest._resolve_test_url()
    assert neon_secret not in str(exc_explicit.value)

    # Explicit opt-in allows a dedicated Neon test branch.
    monkeypatch.setenv("ALLOW_REMOTE_TEST_DB", "1")
    assert test_conftest._resolve_test_url() == neon_test_url
