"""
Tests for clean interruption handling.

- An interrupted download never leaves a '.part' or final file behind
- Extraction goes through a temporary folder (no half-installed repository)
- The Pelican process group is terminated
- The CLI exits with code 130 on Ctrl+C
"""

import subprocess
import sys
import time
import zipfile

import pytest

from als_prognosis.backends.pelican import run, setup
from als_prognosis.cli import als_prognosis_cli as cli


class _FakeResponse:
    headers = {"content-length": "100"}

    def raise_for_status(self):
        pass

    def iter_content(self, block_size):
        yield b"abc"
        raise KeyboardInterrupt


def test_interrupted_download_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.requests, "get", lambda *a, **k: _FakeResponse())
    dest = tmp_path / "repo.zip"

    with pytest.raises(KeyboardInterrupt):
        setup._download_file(url="http://x", destination=dest, label="test")

    assert not dest.exists()
    assert not (tmp_path / "repo.zip.part").exists()


def test_extract_zip_moves_content_and_cleans_tmp(tmp_path):
    zip_path = tmp_path / "repo.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr("Models/model.txt", "m")
        z.writestr("minc-toolkit-extras/tool.sh", "t")
    target = tmp_path / "pelican"
    target.mkdir()

    setup._extract_zip(zip_path, target, label="test")

    assert (target / "Models" / "model.txt").exists()
    assert (target / "minc-toolkit-extras" / "tool.sh").exists()
    assert not (target / ".pelican_extract_tmp").exists()


def test_terminate_process_group_stops_children():
    process = subprocess.Popen(
        ["bash", "-c", "sleep 60 & sleep 60"], start_new_session=True
    )
    time.sleep(0.3)
    run._terminate_process_group(process, timeout=5)
    assert process.poll() is not None


def test_cli_exits_130_on_keyboard_interrupt(monkeypatch):
    def _raise():
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_main", _raise)
    monkeypatch.setattr(cli.signal, "signal", lambda *a, **k: None)

    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 130
