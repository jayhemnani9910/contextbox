"""Smoke tests: store a sample context, find it again, and drive the CLI."""

import json

from click.testing import CliRunner

from contextbox import ContextBox
from contextbox.cli import _has_screenshot, cli, extract_urls_enhanced


def test_capture_and_search(tmp_path):
    app = ContextBox({"database": {"db_path": str(tmp_path / "test.db")}})
    context_id = app.capture_context(
        {"active_window": {"title": "Terminal"}, "clipboard": "fix login timeout"}
    )

    assert app.get_context(context_id) is not None
    assert app.database.search_contexts("login")
    assert not app.database.search_contexts("nothing-like-this")


def test_extract_urls():
    text = "See https://docs.python.org/3/library/sqlite3.html for details"
    assert extract_urls_enhanced(text) == ["https://docs.python.org/3/library/sqlite3.html"]


def test_cli_version_and_empty_list(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert "ContextBox" in result.output

    result = runner.invoke(cli, ["--log-level", "error", "list"])
    assert result.exit_code == 0


def test_stored_screenshot_indicators(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    app = ContextBox()
    db = app.database
    artifact = app.store_context({
        "capture": {},
        "artifacts": [{"kind": "screenshot", "metadata": {"path": "capture.png"}}],
    })
    legacy = db.create_capture(notes=json.dumps({"artifacts": {"screenshot": "old.png"}}))
    direct = db.create_capture(screenshot_path="direct.png")
    missing = db.create_capture(notes="plain text")
    db.create_artifact(missing, kind="clipboard", text="screenshot.png")
    current = app.store_context({"artifacts": {"screenshot": "new.png"}})

    assert db.get_capture(int(current))["screenshot_path"] == "new.png"
    assert "has_screenshot_artifact" not in db.list_captures()[0]
    listed = {row["id"]: row for row in db.list_captures(include_screenshot_status=True)}
    for capture_id in (artifact, legacy, direct, current):
        assert _has_screenshot(listed[str(capture_id)])
        assert _has_screenshot(app.get_context(str(capture_id)))
    assert not _has_screenshot(listed[str(missing)])
    assert not _has_screenshot(app.get_context(str(missing)))

    runner = CliRunner()
    for output_format in ("table", "tree"):
        result = runner.invoke(cli, ["list", "--format", output_format])
        assert result.exit_code == 0, result.output
        assert result.output.count("📷") == 4


def test_unrelated_screenshot_metadata(tmp_path):
    app = ContextBox({"database": {"db_path": str(tmp_path / "test.db")}})
    malformed = app.store_context({"artifacts": {"screenshot": {"status": "failed"}}})
    assert not _has_screenshot(app.get_context(malformed))
    assert not _has_screenshot({"capture": None, "notes": "not JSON"})
    assert not _has_screenshot({"notes": "[]"})
