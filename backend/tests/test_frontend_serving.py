from fastapi.testclient import TestClient

from tribunal.api.app import create_app
from tribunal.context import build_context
from tribunal.settings import load_settings, reset_settings_cache


def _client(fake_ocr):
    reset_settings_cache()
    return TestClient(create_app(build_context(load_settings(), ocr_override=fake_ocr, migrate=True)))


def test_frontend_served_at_root(test_env, monkeypatch, fake_ocr):
    web = test_env["tmp"] / "web"
    (web / "assets").mkdir(parents=True)
    (web / "index.html").write_text("<title>Tribunal</title>", encoding="utf-8")
    (web / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    monkeypatch.setenv("SERVE_FRONTEND_DIR", str(web))
    client = _client(fake_ocr)
    root = client.get("/")
    assert root.status_code == 200 and "Tribunal" in root.text
    assert client.get("/assets/app.js").status_code == 200
    health = client.get("/healthz")
    assert health.status_code == 200 and health.json()["status"] == "ok"
    assert client.get("/api/me").status_code == 401


def test_no_frontend_by_default(test_env, fake_ocr):
    assert _client(fake_ocr).get("/").status_code == 404
