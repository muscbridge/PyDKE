# NeuroDock and pyDKE 2.0.1

## Build the release once

From the repository root, build the source distribution and universal wheel
for the native Python release. Use the same wheel for the Linux AMD64 image.
Docker verifies its SHA-256 checksum and installs it without patching the
Python modules.

```bash
uv build
wheel=pydke-2.0.1-py3-none-any.whl
(cd dist && shasum -a 256 "$wheel" > "$wheel.sha256")
docker build --platform linux/amd64 -t neurodock:pydke-2.0.1 .
bash docker/test.sh neurodock:pydke-2.0.1
```

If you already built and tested the native packages, keep the existing
wheel and checksum in `dist/` and skip the first three commands. The
checksum file must contain the digest, two spaces and the bare wheel
filename. Use the identical wheel, source archive and checksums for the
GitHub release.

## Verify the candidate

Check that the native and container commands report `2.0.1`. A synthetic
`--denoise --nofit` run should produce preprocessed data without tensor
metrics. Review the external-tool checks and synthetic tensor values for
the exact image you will upload. The tests do not exercise a full
topup/eddy workflow. Test representative deidentified data before research
use. Clinical use is prohibited.

## Publish the versioned tag

Before publication, confirm redistribution terms and include the applicable
[notices](NOTICE.md) in the Docker Hub description. Sign in to Docker Hub
with an account that has push access to [dmri/neurodock](https://hub.docker.com/r/dmri/neurodock/tags).

```bash
bash docker/publish.sh neurodock:pydke-2.0.1 2.0.1 --publish
```

The script tests the selected image by ID, checks for existing tags locally
and on Docker Hub, then pushes only `dmri/neurodock:2.0.1`. It leaves
`latest` unchanged. Avoid concurrent releases to the same tag. Record the
published manifest digest and verify from a clean Docker host.

```bash
docker run --rm --platform linux/amd64 --pull always dmri/neurodock:2.0.1 pyDKE --version
```
