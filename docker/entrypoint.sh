#!/bin/bash
set -e
source "${FSLDIR}/etc/fslconf/fsl.sh"
# Support both the new prefix and the earlier local NeuroDock runtime.
if [[ -x /opt/pydke/.venv/bin/pydke ]]; then
    export PATH="/opt/pydke/.venv/bin:$PATH"
else
    export PATH="/opt/pydesigner/.venv/bin:$PATH"
fi

# The old NeuroDock guide put a command after the image name.
# Direct flags and a DWI path also work without a command prefix.
case "${1-}" in
    pydke|pyDKE|pydesigner|pyDesigner|PyDesigner)
        tool=$1
        shift
        if [[ $# == 0 ]]; then set -- --help; fi
        if [[ "$tool" == pyDKE ]]; then exec pyDKE "$@"; fi
        ;;
    ""|-*) ;;
    *)
        # FSL and MRtrix utilities can be called directly as in older NeuroDock images.
        if [[ "$1" != */* && ( -x "$FSLDIR/share/fsl/bin/$1" || -x "/usr/lib/mrtrix3/bin/$1" ) ]]; then
            exec "$@"
        fi
        ;;
esac
exec pydke "$@"
