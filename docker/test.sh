#!/usr/bin/env bash
# Accept a local tag or immutable local image ID. Never pull, mount data or push.
set -euo pipefail
cd "$(dirname "$0")"
image=${1:?Pass the local pyDKE image tag or ID}
id=$(docker image inspect --format '{{.Id}}' "$image")
platform=$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$id")
[[ "$platform" == linux/amd64 ]] || { echo "Unexpected platform $platform" >&2; exit 1; }
run=(docker run --rm --network none --pull never --platform linux/amd64)
version=$("${run[@]}" "$id" --version)
[[ "$version" == 2.0.1 ]] || { echo "Unexpected version $version" >&2; exit 1; }
help_text=$("${run[@]}" "$id" --help)
[[ "$help_text" == "usage: pydke "* && "$help_text" != *pydesigner* ]] || { echo "Unexpected CLI help" >&2; exit 1; }
mixed_case=$("${run[@]}" "$id" pyDKE --help)
[[ "$mixed_case" == "usage: pyDKE "* ]] || { echo "pyDKE command failed" >&2; exit 1; }
for command in pydke pydesigner; do
    [[ "$("${run[@]}" "$id" "$command" --version)" == 2.0.1 ]] || { echo "Failed $command" >&2; exit 1; }
done
echo "PASS  pyDKE 2.0.1, pydke, direct flags and the pydesigner alias"
"${run[@]}" --entrypoint /bin/bash "$id" -ec '
    test "$(id -u)" -ne 0
    test -w /data
    test -s /opt/pydke/pydke-2.0.1-py3-none-any.whl.sha256
    test -s /opt/pydke/LICENSE && test -s /opt/pydke/NOTICE.md
    test "$(cat "$FSLDIR/etc/fslversion")" = 6.0.7.18
    test -s /usr/share/doc/mrtrix3/copyright
    test "$(dpkg-query -W mrtrix3 | cut -f2)" = 3.0.4-1build2
'
for test_script in check_sources.py smoke.py; do
    "${run[@]}" -i --entrypoint /bin/bash "$id" -ec \
        'source "$FSLDIR/etc/fslconf/fsl.sh"; exec python -' < "$test_script"
done
echo "Passed offline checks for $id"
