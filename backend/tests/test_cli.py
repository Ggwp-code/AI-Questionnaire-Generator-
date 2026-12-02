from tribunal.cli import main


def test_check_config_ok(test_env, capsys):
    assert main(["check-config"]) == 0
    assert capsys.readouterr().out.startswith("OK test-1+")


def test_check_config_reports(test_env, monkeypatch, capsys):
    monkeypatch.delenv("DATABASE_URL")
    assert main(["check-config"]) == 2
    assert "- DATABASE_URL is required but not set" in capsys.readouterr().err


def test_scan_text(test_env, tmp_path, capsys):
    scan = tmp_path / "scan"
    scan.mkdir()
    f = scan / "a.txt"
    f.write_text("hello \U0001F600", encoding="utf-8")
    args = ["scan-text", "--config", str(test_env["runtime"]), str(scan)]
    assert main(args) == 1
    assert ":1:7 U+1F600" in capsys.readouterr().out
    f.write_text("hello", encoding="utf-8")
    assert main(args) == 0


def test_scan_text_missing_path(test_env, tmp_path, capsys):
    missing = tmp_path / "nope"
    assert main(["scan-text", "--config", str(test_env["runtime"]), str(missing)]) == 2
    assert "nope: path does not exist" in capsys.readouterr().err


def test_scan_text_unreadable_file(test_env, tmp_path, capsys):
    (tmp_path / "bad.txt").write_bytes(b"\xff\xfe\xfa")
    assert main(["scan-text", "--config", str(test_env["runtime"]), str(tmp_path)]) == 2
    assert "bad.txt: not scanned" in capsys.readouterr().err


def test_check_config_reports_credentials(test_env, monkeypatch, capsys):
    from pathlib import Path
    monkeypatch.setenv("RUNTIME_CONFIG", str(Path(__file__).parents[1] / "config" / "runtime.example.yaml"))
    for name in ("TRIBUNAL_WRITER_MODEL", "TRIBUNAL_REASONER_MODEL", "TRIBUNAL_REVIEWER_MODEL"):
        monkeypatch.setenv(name, "m")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert main(["check-config"]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_serve_refuses_unmigrated_database(test_env, capsys):
    for command in ("serve", "worker"):
        assert main([command]) == 2
        assert "database is not migrated: run tribunal db-upgrade" in capsys.readouterr().err


def test_serve_leaves_logging_to_the_app(ctx, monkeypatch):
    import uvicorn

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append(kw))
    assert main(["serve"]) == 0
    assert calls[0]["log_config"] is None
