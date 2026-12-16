"""Exercise the real CLI and output handling without running external imaging tools."""

import shutil
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest


@pytest.fixture
def run_cli(monkeypatch, tmp_path):
    # main checks for both tools at import time, even when all imaging steps are mocked.
    which = shutil.which

    def find_tool(name, *args, **kwargs):
        if name in ("dwidenoise", "fsl"):
            return f"/mock/bin/{name}"
        return which(name, *args, **kwargs)

    with patch("shutil.which", side_effect=find_tool):
        from pydesigner import main as cli

    image = Mock(echotime=[0.09])
    image.cat.side_effect = lambda **kwargs: (tmp_path / "working.mif").touch()
    monkeypatch.setattr(cli, "DWIParser", Mock(return_value=image))

    def dwi_file(path):
        return Mock(
            isAcquisition=lambda: True,
            isPartialFourier=lambda: False,
            getFull=lambda: path,
            getName=lambda: Path(path).stem,
        )

    monkeypatch.setattr(cli, "DWIFile", dwi_file)
    info = Mock()
    info.commandhistory.return_value = ["mock command"]
    info.shells.return_value = [0, 1000, 2000]
    monkeypatch.setattr(cli, "mrinfoutil", info)

    # Leave the CLI's real file moves and directory checks in place.
    steps = Mock()
    for step in (
        "miftonii", "denoise", "degibbs", "undistort", "csfmask",
        "brainmask", "smooth", "riciancorrect", "extractmeanbzero", "extractmeanshell",
    ):
        getattr(steps, step).side_effect = lambda output, **kwargs: Path(output).touch()
    monkeypatch.setattr(cli, "mrpreproc", steps)
    commands = Mock()
    commands.run.return_value.returncode = 0
    monkeypatch.setattr(cli, "subprocess", commands)
    monkeypatch.setattr(cli, "snrplot", Mock())
    monkeypatch.setattr(cli, "motionplot", Mock())
    monkeypatch.setattr(cli.dp, "fit_regime", Mock())
    monkeypatch.setattr(cli.filters, "median", Mock())

    def run(*flags):
        monkeypatch.setattr(sys, "argv", ["pydke", *flags, "--output", str(tmp_path), "input.nii"])
        cli.main()
        assert (tmp_path / "dwi_preprocessed.nii").is_file()
        return cli

    return run


@pytest.mark.parametrize(
    "flags",
    [
        (),
        ("--denoise",),
        ("--standard",),
        ("--nooutliers",),
        ("--akc",),
        ("--akc", "--nooutliers"),
        ("--standard", "--nooutliers", "--noqc"),
    ],
)
def test_nofit_keeps_preprocessing_and_skips_metrics(run_cli, tmp_path, flags, caplog):
    cli = run_cli("--nofit", *flags)
    if "--standard" in flags or "--denoise" in flags:
        cli.mrpreproc.denoise.assert_called_once()
    if "--standard" in flags:
        cli.mrpreproc.undistort.assert_called_once()
    if "--akc" in flags or "--nooutliers" in flags:
        assert "--nofit" in caplog.text
    cli.dp.fit_regime.assert_not_called()
    assert not (tmp_path / "metrics").exists()
    assert not (tmp_path / "metrics_qc" / "fitting").exists()


def test_nofit_leaves_existing_maps_unfiltered(run_cli, tmp_path):
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    existing = metrics / "dti_fa.nii"
    existing.write_bytes(b"original")
    cli = run_cli("--resume", "--nofit", "--median")
    cli.dp.fit_regime.assert_not_called()
    cli.filters.median.assert_not_called()
    assert existing.read_bytes() == b"original"


@pytest.mark.parametrize("flags", [(), ("--standard",), ("--akc", "--nooutliers")])
def test_fitting_still_runs_by_default(run_cli, tmp_path, flags):
    cli = run_cli(*flags)
    cli.dp.fit_regime.assert_called_once()
    kwargs = cli.dp.fit_regime.call_args.kwargs
    assert kwargs["input"] == str(tmp_path / "dwi_preprocessed.nii")
    assert kwargs["akc"] == ("--akc" in flags)
    assert kwargs["irlls"] == ("--nooutliers" not in flags)
    assert (tmp_path / "metrics").is_dir()
    assert (tmp_path / "metrics_qc" / "fitting").is_dir()
