Install NeuroDock
=================

NeuroDock packages the pyDKE command, FSL and MRtrix3. This branch builds
the pyDKE 2.0.0 release with the updated command name. The target is Linux
AMD64. Apple silicon Macs use Docker Desktop's x86-64 emulation.

Build and check the local image
--------------------------------

From the repository root, run the following commands with Docker running.
The build downloads dependencies and verifies the official wheel's SHA-256.
The test containers run offline with synthetic data and no host mounts.

.. code-block:: console

    $ docker build --platform linux/amd64 -t neurodock:pydke-2.0.0 .
    $ bash docker/test.sh neurodock:pydke-2.0.0

The version check should print ``2.0.0``.

.. code-block:: console

    $ docker run --rm --platform linux/amd64 neurodock:pydke-2.0.0 pyDKE --version

Using Docker Hub
----------------

Check the `published tags`_ for the exact version you need. Older tags,
including historical versions of ``latest``, can contain PyDesigner.
The local tag used above does not require a registry account. To use a
published image instead, substitute its complete tagged name in the
examples on the next page.

.. _published tags: https://hub.docker.com/r/dmri/neurodock/tags

Read the `software notices`_ before using or redistributing the image.
Please register with `FSL`_ if you have not already done so.

.. _software notices: https://github.com/muscbridge/PyDKE/blob/master/LICENSE
.. _FSL: https://fsl.fmrib.ox.ac.uk/fsldownloads_registration
