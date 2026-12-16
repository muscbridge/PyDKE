# NeuroDock release checklist

[Docker Hub](https://hub.docker.com/r/dmri/neurodock/tags) is the existing
registry for NeuroDock. Use the repository `dmri/neurodock`. The older local
name `dmri/neurodock/pydesigner-dwi` is a different image reference.

## Verify the candidate

Run these commands from the repository root. The second command tests the
image by its ID. Neither command publishes anything.

```bash
image_id=$(docker image inspect --format '{{.Id}}' neurodock:pydke-2.0.0)
bash docker/test.sh "$image_id"
```

Check the installed package versions and confirm that the output contains
the expected tensor values. Test with a representative, deidentified
dataset before using it for a research workflow. Clinical use is prohibited.
The synthetic checks cover neither topup/eddy execution nor all acquisition
options. Check the documented behavior of `--nofit` before release.

The Dockerfile builds from the verified GitHub release wheel and the
dependency lockfile. A freshly built image can have a different digest
from the local archive made with the earlier runtime. Always test the
specific image intended for distribution.

## Publish a versioned tag

A maintainer with push access should review [the software notices](NOTICE.md),
confirm redistribution terms and include the applicable notices in the Hub
description. Check the target tag is free and retain older tagged versions.
Sign in through Docker Desktop or `docker login`. Do not paste credentials
into scripts or project files.

When publication has been authorized, the command below uploads a release
candidate with a new tag. It does not change `latest`. Replace the candidate
tag only after checking the public tag list.

```bash
bash docker/publish.sh neurodock:pydke-2.0.0 2.0.0-rc.1 --publish
```

Record the manifest digest and verify the version on a clean Docker host.
Publish a stable version only after reviewing the test results. Keep any
change to `latest` separate so existing scripts do not switch versions
unexpectedly.
