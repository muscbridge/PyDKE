#!/usr/bin/env bash
# Explicit maintainer action only. Refuse existing local or remote tags.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# != 3 || "${3-}" != --publish || "${2-}" != 2.0.1 ]]; then
    echo "Usage: bash publish.sh LOCAL_IMAGE 2.0.1 --publish" >&2
    exit 2
fi
target="dmri/neurodock:$2"
id=$(docker image inspect --format '{{.Id}}' "$1")
bash test.sh "$id"
local_id=$(docker image ls --quiet --filter "reference=$target")
[[ -z "$local_id" ]] || { echo "A local $target already exists. Stopping." >&2; exit 1; }
if status=$(docker manifest inspect "$target" 2>&1); then
    echo "$target is already published. Stopping." >&2
    exit 1
fi
case "$status" in
    "no such manifest: $target"|"no such manifest: docker.io/$target"|"manifest unknown: manifest unknown") ;;
    *) echo "Registry check failed. No upload attempted." >&2; echo "$status" >&2; exit 1 ;;
esac
docker image tag "$id" "$target"
docker image push "$target"
docker buildx imagetools inspect "$target"
