from __future__ import annotations

import os
from datetime import UTC

import numpy as np
import pytest
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError

from tribunal.cli import main
from tribunal.db.migrate import upgrade
from tribunal.db.models import Base, Document, Passage, Subject, User
from tribunal.db.session import make_engine, make_session_factory


def _factory(tmp_path):
    url = f"sqlite:///{tmp_path}/m.db"
    upgrade(url)
    return make_session_factory(make_engine(url))


def _seed(session):
    user = User(email="a@example.org")
    session.add(user)
    session.flush()
    s1, s2 = Subject(name="s1", owner_id=user.id), Subject(name="s2", owner_id=user.id)
    session.add_all([s1, s2])
    session.flush()
    return user, s1, s2


def _doc(user, subject, h="h"):
    return Document(
        subject_id=subject.id, uploaded_by=user.id, filename="f.pdf", content_hash=h,
        storage_key="k", size_bytes=1, ocr_languages=["eng"],
    )


def test_upgrade_matches_models(tmp_path):
    url = f"sqlite:///{tmp_path}/m.db"
    upgrade(url)
    with make_engine(url).connect() as conn:
        assert compare_metadata(MigrationContext.configure(conn), Base.metadata) == []


def test_upgrade_idempotent(tmp_path):
    url = f"sqlite:///{tmp_path}/m.db"
    upgrade(url)
    upgrade(url)


def test_document_hash_unique_per_subject(tmp_path):
    factory = _factory(tmp_path)
    with factory.begin() as session:
        user, s1, s2 = _seed(session)
        session.add_all([_doc(user, s1), _doc(user, s2)])
    with pytest.raises(IntegrityError), factory.begin() as session:
        user, s1 = session.query(User).one(), session.query(Subject).filter_by(name="s1").one()
        session.add(_doc(user, s1))


def test_embedding_roundtrip(tmp_path):
    factory = _factory(tmp_path)
    vec = np.arange(4, dtype=np.float32)
    with factory.begin() as session:
        user, s1, _ = _seed(session)
        doc = _doc(user, s1)
        session.add(doc)
        session.flush()
        session.add(Passage(document_id=doc.id, subject_id=s1.id, page_number=1, char_start=0,
                            char_end=4, text="abcd", embedding=vec, extraction_version="v1"))
    with factory.begin() as session:
        got = session.query(Passage).one().embedding
    assert np.array_equal(got, vec)


def test_utc_timestamps(tmp_path):
    factory = _factory(tmp_path)
    with factory.begin() as session:
        _seed(session)
    with factory.begin() as session:
        assert session.query(User).one().created_at.tzinfo is UTC


def test_defaults(tmp_path):
    factory = _factory(tmp_path)
    with factory.begin() as session:
        user, s1, _ = _seed(session)
        doc = _doc(user, s1)
        session.add(doc)
        session.flush()
        assert (len(doc.id), doc.status, user.is_admin) == (32, "queued", False)


def test_cli_db_upgrade(test_env, capsys):
    assert main(["db-upgrade"]) == 0
    assert "database at head" in capsys.readouterr().out


@pytest.fixture
def exported(monkeypatch):
    monkeypatch.setenv("TRIBUNAL_WRITER_MODEL", "leaked-model")
    monkeypatch.setenv("PDF_FONT_REGULAR", "/leaked/font.ttf")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")


@pytest.fixture
def env_after_export(exported, request):
    # Requesting settings and snapshot from here guarantees the export happens before test_env runs.
    return request.getfixturevalue("settings"), request.getfixturevalue("snapshot")


def test_env_does_not_leak(env_after_export):
    settings, snapshot = env_after_export
    assert settings.pdf_font_regular is None
    assert settings.log_level == "INFO"
    assert "TRIBUNAL_WRITER_MODEL" not in os.environ
    assert "leaked-model" not in str(snapshot.as_json())


def test_postgres_target_in_use(settings):
    if not os.environ.get("TRIBUNAL_TEST_POSTGRES_URL"):
        pytest.skip("TRIBUNAL_TEST_POSTGRES_URL is not set")
    from sqlalchemy import text

    from tribunal.context import _at_head

    assert make_url(settings.database_url).get_backend_name() == "postgresql"
    upgrade(settings.database_url)
    engine = make_engine(settings.database_url)
    assert _at_head(engine)
    with engine.connect() as conn:
        assert "vector" in set(conn.execute(text("SELECT extname FROM pg_extension")).scalars())


def test_startup_check_tells_behind_from_ahead(test_env):
    from sqlalchemy import text

    from tribunal.context import build_context
    from tribunal.errors import ConfigurationError
    from tribunal.settings import load_settings

    settings = load_settings()
    with pytest.raises(ConfigurationError) as behind:  # empty database
        build_context(settings, migrate=False)
    assert behind.value.problems == ["database is not migrated: run tribunal db-upgrade"]
    upgrade(settings.database_url)
    build_context(settings, migrate=False)
    engine = make_engine(settings.database_url)
    with engine.begin() as conn:
        conn.execute(text("UPDATE alembic_version SET version_num = 'from_a_newer_release'"))
    with pytest.raises(ConfigurationError) as ahead:
        build_context(settings, migrate=False)
    (message,) = ahead.value.problems
    assert "newer version" in message and "snapshot" in message and "db-upgrade" not in message


def test_engine_hides_sql_parameters(tmp_path):
    assert make_engine(f"sqlite:///{tmp_path}/x.db").hide_parameters is True
