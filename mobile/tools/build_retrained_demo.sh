#!/usr/bin/env bash
# Convert one approved stage-end request and build its demo APK.
set -euo pipefail

if [[ $# != 2 || $2 != *@* ]]; then
    echo "Usage: $0 <app-commit> <approved-request.json@sha256>" >&2
    exit 2
fi
request=${2%@*}
request_sha=${2##*@}
if [[ $request != /* || ! $request_sha =~ ^[0-9a-f]{64}$ ]]; then
    echo "Use an absolute request path and its approved SHA-256" >&2
    exit 2
fi
: "${NOVA508_SWAP_WORK:?Approved work root}" "${NOVA508_SWAP_REFERENCE:?Sealed val50 reference}"
# The converter checkout supplies the export.e02v2_raw module used below.
: "${NOVA508_SWAP_APPROVAL:?Approved roots configuration}" "${NOVA508_SWAP_CONVERTER:?C14 converter checkout}"

tools_dir=$(cd "$(dirname "$0")" && pwd)
app_commit=$(git -C "$tools_dir" rev-parse --verify "$1^{commit}")
python_bin=${NOVA508_PYTHON:-python3}
root="$HOME/nova508_data/builds"
conversion="$root/retrained-${request_sha:0:16}-conversion"
profile=detector-only
if [[ -n ${NOVA508_REPORT6_DIR:-} || -n ${NOVA508_REPORT6_PINS:-} ]]; then
    if [[ -z ${NOVA508_REPORT6_DIR:-} || ! ${NOVA508_REPORT6_PINS:-} =~ ^[0-9a-f]{64}$ ]]; then
        echo "Use both Report6 package settings or neither" >&2
        exit 2
    fi
    profile=$NOVA508_REPORT6_PINS
fi
out="$root/retrained-${request_sha:0:16}-${app_commit:0:12}-${profile:0:16}"

(
    cd "$NOVA508_SWAP_CONVERTER"
    "$python_bin" -m export.e02v2_raw --work "$NOVA508_SWAP_WORK" \
        --request "$request" --request-sha256 "$request_sha" --reference "$NOVA508_SWAP_REFERENCE" \
        --approval "$NOVA508_SWAP_APPROVAL" --out "$conversion"
)
bash "$tools_dir/build_interim_demo.sh" --live-preview plain "$app_commit" "$conversion" "$out" 25 0.70 aware
