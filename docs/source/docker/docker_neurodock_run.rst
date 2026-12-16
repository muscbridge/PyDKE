Run NeuroDock
=============

Check the command name and version
----------------------------------

Run the commands below after building or loading the local image.
The ``--rm`` flag removes the temporary container after it exits. The
image remains available for the next run.

.. code-block:: console

    $ docker run --rm --platform linux/amd64 neurodock:pydke-2.0.0 pyDKE --help
    $ docker run --rm --platform linux/amd64 neurodock:pydke-2.0.0 pydke --version

The launcher accepts ``pyDKE``, ``pydke`` and direct flags. Older scripts
can still use ``pydesigner``. The Python import namespace remains
``pydesigner``.

Process a dataset
-----------------

This example assumes a POSIX shell, a DWI with matching gradient and JSON
sidecars in the current directory, and a matching mask called
``brain_mask.nii``. It runs denoising and fitting. Use a fresh output
directory writable by the container user. On Linux, check directory
ownership if writing fails.

.. code-block:: console

    $ mkdir -p processed
    $ docker run --rm --platform linux/amd64 --network none \
        -v "$PWD:/data:ro" -v "$PWD/processed:/output" \
        neurodock:pydke-2.0.0 pyDKE --denoise \
        --user_mask /data/brain_mask.nii --output /output /data/dwi.nii

Only the output directory is mounted read-write. Results remain on the host
after Docker removes the container. Limit the input mount to the intended
dataset. See `Docker bind mounts`_ for details.

.. _Docker bind mounts: https://docs.docker.com/engine/storage/bind-mounts/

Release notes
-------------

The 2.0.0 wheel supports standard MP-PCA. The adaptive and complex-phase
development features are outside this release. In this version, ``--nofit``
can be overridden by option processing. Check logs before relying on a
preprocessing-only run. For fitting, provide a compatible mask or use
``--mask``. Restrict downstream summaries to finite in-mask values.

The default working directory is ``/data``. The image contains the
pyDKE license and dependency notices at ``/opt/pydke/LICENSE`` and
``/opt/pydke/NOTICE.md``.
