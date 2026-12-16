
pyDKE
==========

.. image:: https://img.shields.io/docker/pulls/dmri/neurodock?style=flat-square
   :target: https://hub.docker.com/r/dmri/neurodock
   :alt: Docker Pulls

.. image:: https://img.shields.io/github/downloads-pre/muscbridge/PyDKE/latest/total?style=flat-square
   :target: https://github.com/muscbridge/PyDKE/releases/latest
   :alt: GitHub release (latest SemVer including pre-releases)

.. image:: https://img.shields.io/readthedocs/pydesigner?style=flat-square
   :target: https://pydesigner.readthedocs.io/en/latest/?badge=latest
   :alt: Documentation Status

.. image:: https://results.pre-commit.ci/badge/github/muscbridge/pyDKE/master.svg
   :target: https://results.pre-commit.ci/latest/github/muscbridge/pyDKE/master
   :alt: pre-commit.ci status

Welcome to the official pyDKE project!
*******************************************

pyDKE was inspired by `NYU's DESIGNER`_ dMRI preprocessing pipeline
to bring pre- and post- processing to every MRI imaging scientist. With pyDKE,
users are no longer confined to specific file types, operating systems,
or complicated scripts just to extract DTI or DKI parameters –
pyDKE makes this easy, and you will love it!

.. _NYU's DESIGNER: https://github.com/NYU-DiffusionMRI/DESIGNER

.. image:: https://i.imgur.com/YeCvz8s.png
   :width: 512pt
   :target: https://pydesigner.readthedocs.io/en/latest/
   :alt: Click here to view documentation

.. image:: https://img.youtube.com/vi/mChQFuQqX3k/maxresdefault.jpg
    :width: 512pt
    :alt: pyDKE Walkthrough Video: Software Setup & Usage
    :target: https://www.youtube.com/watch?v=mChQFuQqX3k

Notable Features
================

- **100% Python-based** scripts
- **Minimized package dependencies** for small package footprint
- Preprocessing designed to **boost SNR**
- **Accurate and fast** DTI and DKI metrics via cutting-edge algorithms
- **One-shot** preprocessing to parameter extraction
- **Cross-platform compatibility** between Windows, Mac and Linux using Docker
- Highly flexible and **easy to use**
- **Parallel processing** for quicker preprocessing and parameterization
- **Easy install** with `pip`
- Input **file-format agnostic** – works with .nii, .nii.gz, .mif and dicoms
- **Quality control metrics** to evaluate data integrity – SNR graphs, outlier voxels, and head motion
- Uses the **latest techniques** from DTI/DKI/FBI literature
- Works with **DTI**, **DKI**, **WMTI**, **FBI**, or **FBWM** datasets
- Supports **multi-TE** dataset processing
- **Tractography ready:** Computes ODF spherical harmonic expansion for MRtrix3, and .fib files for DSI Studio
- Installable modules for **Python or Jupyter Notebook scripting** of custom workflows


We welcome all DTI/DKI researchers to evaluate this software and pass
on their feedback or issues through the `Issues`_ and `Discussion`_ page of this
project’s GitHub repository.

.. _Issues: https://github.com/muscbridge/PyDKE/issues
.. _Discussion: https://github.com/muscbridge/PyDKE/discussions

**System Requirements**
   Parallel processing in pyDKE scales almost linearly with the
   nummber of CPU cores present. The application is also memory-intensive
   due to the number of parameter maps being computed.

   Based on this evaluation, for processing a single DWI using
   pyDKE, we recommend the following minimum system specifications:

   - Ubuntu 18.04
   - Intel i7-9700 or AMD Ryzen 1800X [8 cores]
   - 16 GB RAM
   - 12 GB free storage
   - Nvidia CUDA-enabled GPU

pyDKE in Container
==================

`NeuroDock`_ bundles pyDKE, FSL and MRtrix3. Version 2.0.1 uses the same
wheel as the native release and honors ``--nofit`` for preprocessing-only
runs. The image targets Linux AMD64. Apple silicon Macs require Docker Desktop
with x86-64 emulation. Older NeuroDock tags may still run PyDesigner.

To build locally, run these commands from the repository root with
``uv``, ``shasum`` and Docker available.

.. code-block:: console

    $ uv build --wheel
    $ (cd dist && shasum -a 256 pydke-2.0.1-py3-none-any.whl > pydke-2.0.1-py3-none-any.whl.sha256)
    $ docker build --platform linux/amd64 -t neurodock:pydke-2.0.1 .
    $ bash docker/test.sh neurodock:pydke-2.0.1
    $ docker run --rm --platform linux/amd64 neurodock:pydke-2.0.1 pyDKE --help

The container also accepts ``pydke``, the legacy ``pydesigner`` alias and
direct flags. Use the `container guide`_ for data mounts and examples.

Use is limited to noncommercial research. Read the `software notices`_
before use or redistribution. If you are new to FSL, please complete
`FSL registration`_ so the developers receive credit for its use.

.. _NeuroDock: https://hub.docker.com/r/dmri/neurodock
.. _container guide: docs/source/docker/docker_neurodock_run.rst
.. _software notices: docker/NOTICE.md
.. _FSL registration: https://fsl.fmrib.ox.ac.uk/fsldownloads_registration


Cite pyDKE
===============
Please include the following citation if you used pyDKE in your
work or publication:

1. Siddhartha Dhiman, Joshua B Teves, Kathryn E Thorn, Emilie T McKinnon, Hunter G Moss, Vitria Adisetiyo, Benjamin Ades-Aron, Jelle Veraart, Jenny Chen, Els Fieremans, Andreana Benitez, Joseph A Helpern, Jens H Jensen. pyDKE: A Pythonic Implementation of the DESIGNER Pipeline for Diffusion Tensor and Diffusional Kurtosis Imaging. bioRxiv 2021.10.20.465189. doi: 10.1101/2021.10.20.465189

References
==========

The pyDKE software packages is based upon the the references
listed below. Please be sure to cite them if pyDKE was used
in any publications.

1. Jensen JH, Helpern JA, Ramani A, Lu H, Kaczynski K. Diffusional kurtosis imaging: the quantification of non-Gaussian water diffusion by means of MRI. Magn Reson Med 2005;53:1432-1440. doi: 10.1002/mrm.20508
2. Jensen JH, Helpern JA. MRI Quantification of non-Gaussian water diffusion by kurtosis analysis. NMR Biomed 2010;23:698-710. doi: 10.1002/nbm.1518
3. Fieremans E, Jensen JH, Helpern JA. White matter characterization with diffusional kurtosis imaging. Neuroimage 2011;58:177-188. doi: 10.1016/j.neuroimage.2011.06.006
4. Tabesh A, Jensen JH, Ardekani BA, Helpern JA. Estimation of tensors and tensor-derived measures in diffusional kurtosis imaging. Magn Reson Med 2011;65:823-836. doi: 10.1002/mrm.22655
5. Glenn GR, Helpern JA, Tabesh A, Jensen JH. Quantitative assessment of diffusional kurtosis anisotropy. NMR Biomed 2015;28:448-459. doi: 10.1002/nbm.3271
6. Jensen JH, Glenn GR, Helpern JA. Fiber ball imaging. Neuroimage 2016; 124:824-833. doi: 10.1016/j.neuroimage.2015.09.049
7. McKinnon ET, Helpern JA, Jensen JH. Modeling white matter microstructure with fiber ball imaging. Neuroimage 2018;176:11-21. doi: 10.1016/j.neuroimage.2018.04.025
8. Ades-Aron B, Veraart J, Kochunov P, McGuire S, Sherman P, Kellner E, Novikov DS, Fieremans E. Evaluation of the accuracy and precision of the diffusion parameter EStImation with Gibbs and NoisE removal pipeline. Neuroimage. 2018;183:532-543. doi: 10.1016/j.neuroimage.2018.07.066
9. Moss H, McKinnon ET, Glenn GR, Helpern JA, Jensen JH. Optimization of data acquisition and analysis for fiber ball imaging. Neuroimage 2019;200;690-703. doi: 10.1016/j.neuroimage.2019.07.005
10. Moss HG, Jensen JH. Optimized rectification of fiber orientation density function. Magn Reson Med. 2020 Jul 25. doi: 10.1002/mrm.28406. Online ahead of print.
