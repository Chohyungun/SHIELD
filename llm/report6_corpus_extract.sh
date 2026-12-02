#!/bin/bash
set -euo pipefail
umask 077

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
project=${NOVA508_DRIVE_PROJECT:?NOVA508_DRIVE_PROJECT에 Drive 프로젝트 폴더를 지정하세요.}
documents=${NOVA508_CORPUS_DOCUMENTS:?NOVA508_CORPUS_DOCUMENTS에 문헌 입력 목록을 지정하세요.}
if ! corpus=$(cd -- "$project/문헌자료" 2>/dev/null && pwd -P); then
    printf '%s\n' 'NOVA508_DRIVE_PROJECT 아래 문헌자료 폴더를 열 수 없습니다.' >&2
    exit 2
fi
if ! python=$(command -v "${NOVA508_PYTHON:-python3}"); then
    printf '%s\n' 'Python 실행 파일을 찾을 수 없습니다. NOVA508_PYTHON을 확인하세요.' >&2
    exit 2
fi
if [[ "$python" != /* ]]; then
    python="$PWD/$python"
fi
output=${NOVA508_CORPUS_OUTPUT:?NOVA508_CORPUS_OUTPUT에 새 출력 폴더를 지정하세요.}
scratch=$(mktemp -d "${TMPDIR:-/tmp}/nova508-l1e.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

swiftc -O -module-cache-path "$scratch/swift" "$repo/llm/report6_corpus_ocr.swift" -o "$scratch/vision"
cat > "$scratch/ocr" <<'SCRIPT'
#!/bin/bash
set -euo pipefail
vision=${0%/*}/vision
if "$vision" "$@"; then
    exit 0
fi
if command -v tesseract >/dev/null 2>&1; then
    pdftoppm -gray -singlefile -scale-to 2400 -f "$2" -l "$2" "$1" |
        tesseract stdin stdout -l eng
else
    exit 3
fi
SCRIPT
chmod 700 "$scratch/ocr"

cd -- "$repo"
"$python" -m llm.report6_corpus "$corpus" --documents "$documents" --ocr "$scratch/ocr" --output "$output"
