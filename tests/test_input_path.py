"""
Tests for resolving the manifest `path` column.

- Absolute paths are used as is
- Relative paths are resolved next to the manifest CSV
- If not found there, fall back to the current working directory
"""

from als_prognosis.pipeline.run_pipeline import resolve_input_path


def test_relative_path_resolved_next_to_manifest(tmp_path, monkeypatch):
    manifest_dir = tmp_path / "inputs"
    (manifest_dir / "t1w").mkdir(parents=True)
    img = manifest_dir / "t1w" / "x.nii.gz"
    img.touch()
    monkeypatch.chdir(tmp_path)  # cwd differs from the manifest folder

    assert resolve_input_path("t1w/x.nii.gz", manifest_dir) == img.resolve()


def test_absolute_path_unchanged(tmp_path):
    img = tmp_path / "x.nii.gz"
    img.touch()
    other_dir = tmp_path / "other"
    other_dir.mkdir()

    assert resolve_input_path(str(img), other_dir) == img.resolve()


def test_relative_path_falls_back_to_cwd(tmp_path, monkeypatch):
    manifest_dir = tmp_path / "inputs"
    manifest_dir.mkdir()
    (tmp_path / "data").mkdir()
    img = tmp_path / "data" / "x.nii.gz"
    img.touch()
    monkeypatch.chdir(tmp_path)

    assert resolve_input_path("./data/x.nii.gz", manifest_dir) == img.resolve()


def test_no_input_dir_uses_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_input_path(" x.nii.gz ") == (tmp_path / "x.nii.gz").resolve()
