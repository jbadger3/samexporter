import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "download_all_models.sh"
EXPORT_SCRIPT = SCRIPT.with_name("convert_all_meta_sam2.sh")
pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("bash"),
    reason="requires a Unix shell",
)


@pytest.fixture
def download_env(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    curl = bin_dir / "curl"
    curl.write_text(
        "#!/bin/sh\n"
        'echo "$*" >> "$DOWNLOAD_LOG"\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "-o" ]; then shift; output=$1; fi\n'
        "  shift\n"
        "done\n"
        'printf "checkpoint" > "$output"\n'
        '[ "${FAIL_DOWNLOAD:-0}" = "0" ]\n'
    )
    curl.chmod(0o755)
    return {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "DOWNLOAD_LOG": str(tmp_path / "downloads.log"),
        "FAIL_DOWNLOAD": "0",
    }


def test_sam2_only_downloads_all_checkpoints_and_skips_existing(tmp_path, download_env):
    command = ["bash", str(SCRIPT), "--sam2"]
    subprocess.run(command, cwd=tmp_path, env=download_env, check=True)
    files = sorted((tmp_path / "original_models").glob("*.pt"))
    assert [file.name for file in files] == sorted(
        f"{generation}_hiera_{size}.pt"
        for generation in ("sam2", "sam2.1")
        for size in ("tiny", "small", "base_plus", "large")
    )
    assert all(file.read_text() == "checkpoint" for file in files)
    log = (tmp_path / "downloads.log").read_text().splitlines()
    assert len(log) == 8
    assert all("segment_anything_2/" in entry and "-fL" in entry for entry in log)

    subprocess.run(command, cwd=tmp_path, env=download_env, check=True)
    assert (tmp_path / "downloads.log").read_text().splitlines() == log


def test_failed_download_does_not_leave_partial_checkpoint(tmp_path, download_env):
    download_env["FAIL_DOWNLOAD"] = "1"
    result = subprocess.run(
        ["bash", str(SCRIPT), "--sam2"], cwd=tmp_path, env=download_env
    )
    assert result.returncode != 0
    assert not list((tmp_path / "original_models").iterdir())
    assert len((tmp_path / "downloads.log").read_text().splitlines()) == 1


def test_default_still_downloads_other_families(tmp_path, download_env):
    sam3 = tmp_path / "output_models" / "sam3"
    sam3.mkdir(parents=True)
    (sam3 / "sam3_image_encoder.onnx").touch()
    subprocess.run(["bash", str(SCRIPT)], cwd=tmp_path, env=download_env, check=True)
    log = (tmp_path / "downloads.log").read_text().splitlines()
    assert len(log) == 12
    assert any("segment_anything/sam_vit" in entry for entry in log)
    assert any("MobileSAM" in entry for entry in log)


def test_unknown_option_is_rejected_without_downloading(tmp_path, download_env):
    result = subprocess.run(
        ["bash", str(SCRIPT), "--unknown"],
        cwd=tmp_path,
        env=download_env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Usage:" in result.stderr
    assert not (tmp_path / "original_models").exists()


def test_batch_export_stops_on_first_failure(tmp_path, download_env):
    python = tmp_path / "bin" / "python"
    python.write_text('#!/bin/sh\necho "$*" >> "$EXPORT_LOG"\nexit 1\n')
    python.chmod(0o755)
    download_env["EXPORT_LOG"] = str(tmp_path / "exports.log")
    result = subprocess.run(
        ["bash", str(EXPORT_SCRIPT)], cwd=tmp_path, env=download_env
    )
    assert result.returncode != 0
    assert len((tmp_path / "exports.log").read_text().splitlines()) == 1
