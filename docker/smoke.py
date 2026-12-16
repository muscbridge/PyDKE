"""Offline release checks using generated data only. Run outside the source tree."""

import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

import pydesigner
from pydesigner.fitting.dwipy import DWI
from pydesigner.preprocessing import mrpreproc


def check_tools():
    if version("pydke") != "2.0.1" or pydesigner.__version__ != "2.0.1" or sys.version_info[:2] != (3, 14):
        raise RuntimeError("Expected pyDKE 2.0.1 under Python 3.14")
    if not Path(pydesigner.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("Imported the source tree instead of the installed wheel")
    tools = ("mrconvert", "dwidenoise", "mrdegibbs", "dwifslpreproc", "fsl", "bet", "fslmaths", "eddy", "topup")
    missing = [name for name in tools if not shutil.which(name)]
    if missing:
        raise RuntimeError(f"Missing external tools {missing}")
    print("pyDKE", version("pydke"), "Python", sys.version.split()[0], "NumPy", np.__version__)
    print("FSL", (Path(os.environ["FSLDIR"]) / "etc/fslversion").read_text().strip())
    subprocess.run(["mrconvert", "-version"], check=True)


def preprocessing(root):
    rng = np.random.default_rng(857)
    x, y, z = np.indices((15, 15, 15))
    baseline = 120 + 45 * ((x - 7) ** 2 + (y - 7) ** 2 + (z - 7) ** 2 < 25)
    signal = baseline[..., None] * np.linspace(1, 0.5, 12)
    data = (signal + rng.normal(0, 2, signal.shape)).astype("float32")
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    nib.save(nib.Nifti1Image(data, affine), root / "raw.nii")

    def convert(src, dst):
        subprocess.run(["mrconvert", "-quiet", "-nthreads", "1", root / src, root / dst], check=True)

    convert("raw.nii", "raw.mif")
    clean = str(root / "clean.mif")
    mrpreproc.denoise(str(root / "raw.mif"), clean, extent="3,3,3", nthreads=1)
    mrpreproc.degibbs(clean, str(root / "unringed.mif"), nthreads=1)
    for stem in ("clean", "unringed"):
        convert(stem + ".mif", stem + ".nii")
        image = nib.load(root / (stem + ".nii"))
        values = image.get_fdata()
        np.testing.assert_allclose(image.affine, affine, atol=1e-6)
        if values.shape != data.shape or not np.isfinite(values).all() or np.allclose(values, data):
            raise RuntimeError(f"Invalid {stem} image")
    noise = nib.load(root / "noisemap.nii").get_fdata()
    if noise.shape[:3] != data.shape[:3] or not np.isfinite(noise).all() or np.median(noise) <= 0:
        raise RuntimeError("Invalid MP-PCA noise map")
    subprocess.run(["fslmaths", root / "raw.nii", "-Tmean", root / "mean"],
                   env={**os.environ, "FSLOUTPUTTYPE": "NIFTI"}, check=True)
    np.testing.assert_allclose(nib.load(root / "mean.nii").get_fdata(), data.mean(axis=3), rtol=1e-5)
    print("PASS  MP-PCA, noise map, Gibbs correction, image geometry and FSL temporal mean")


def nofit_cli(root):
    # Exercise the installed command, including sidecars, file moves and MRtrix.
    rng = np.random.default_rng(45)
    directions = rng.normal(size=(30, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    gradients = np.vstack([np.zeros((2, 3)), directions, directions])
    bvals = np.repeat([0, 1000, 2000], [2, 30, 30])
    decay = bvals / 1000 * (gradients**2 @ np.array([1.3, 0.7, 0.4]))
    signal = 1000 * np.exp(-decay + 0.75 * decay**2 / 6)
    data = (signal + rng.normal(0, 4, (12, 12, 12, len(signal)))).astype("float32")
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    nifti = root / "input.nii"
    nib.save(nib.Nifti1Image(data, affine), nifti)
    np.savetxt(root / "input.bvec", gradients.T)
    np.savetxt(root / "input.bval", [bvals], fmt="%d")
    (root / "input.json").write_text(json.dumps({
        "EchoTime": 0.09, "PartialFourier": 1.0,
        "PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.055,
    }))
    output = root / "preproc"
    subprocess.run([
        "pydke", "--denoise", "--nofit", "--noqc", "--nthreads", "1",
        "--output", output, nifti,
    ], check=True, timeout=240)
    result = nib.load(output / "dwi_preprocessed.nii")
    values = result.get_fdata()
    np.testing.assert_allclose(result.affine, affine, atol=1e-6)
    if values.shape != data.shape or not np.isfinite(values).all() or np.allclose(values, data):
        raise RuntimeError("Preprocessing failed to produce valid denoised data")
    for suffix in (".bvec", ".bval", ".json"):
        if not (output / ("dwi_preprocessed" + suffix)).stat().st_size:
            raise RuntimeError("Empty sidecar " + suffix)
    if (output / "metrics").exists() or (output / "metrics_qc/fitting").exists():
        raise RuntimeError("--nofit unexpectedly created fitting output")
    print("PASS  --denoise --nofit preserved 62 volumes and sidecars without fitting")


def tensors(root):
    # A constant directional kurtosis and known diffusion eigenvalues give analytic MD, FA and MK.
    directions = np.random.default_rng(42).normal(size=(30, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    g = np.vstack((np.zeros((2, 3)), directions, directions))
    b = np.repeat([0.0, 1.0, 2.0], [2, 30, 30])
    eigenvalues = np.array([1.3, 0.7, 0.4])
    mk_true = 0.75
    bd = b * (g**2 @ eigenvalues)
    signal = 1000 * np.exp(-bd + mk_true * bd**2 / 6)
    data = np.broadcast_to(signal, (2, 2, 2, len(signal))).copy()
    nib.save(nib.Nifti1Image(data, np.eye(4)), root / "tensor.nii")
    nib.save(nib.Nifti1Image(np.ones(data.shape[:3], dtype=np.uint8), np.eye(4)), root / "brain_mask.nii")
    np.savetxt(root / "tensor.bvec", g.T)
    np.savetxt(root / "tensor.bval", [b * 1000])
    dwi = DWI(str(root / "tensor.nii"), nthreads=1)
    dwi.fit()
    md, _, _, fa, _, _ = dwi.extractDTI()
    mk = dwi.extractDKI()[0]
    fa_true = np.sqrt(1.5) * np.linalg.norm(eigenvalues - eigenvalues.mean()) / np.linalg.norm(eigenvalues)
    for name, result, expected in (("MD", md, eigenvalues.mean()), ("FA", fa, fa_true), ("MK", mk, mk_true)):
        np.testing.assert_equal(result.shape, data.shape[:3])
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-5, err_msg=name)
        print(f"PASS  {name} = {result.mean():.6f} (expected {expected:.6f})")


if __name__ == "__main__":
    check_tools()
    with TemporaryDirectory(prefix="pydke-") as directory:
        preprocessing(Path(directory))
        nofit_cli(Path(directory))
        tensors(Path(directory))
