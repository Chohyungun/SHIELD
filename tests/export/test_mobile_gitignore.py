"""모바일 .gitignore가 빌드 산출물만 제외하고 같은 이름의 소스 폴더는 추적하는지 확인한다."""
from __future__ import annotations

import subprocess

import pytest

IGNORED = ["mobile/build/x", "mobile/app/build/x", "mobile/captures/x", "mobile/.gradle/x", "mobile/local.properties",
           "mobile/app/app-debug.apk"]
NOT_IGNORED = ["mobile/app/src/main/java/org/nova508/ondevice/build/Extra.kt",
               "mobile/app/src/main/java/org/nova508/ondevice/captures/A.kt",
               "mobile/app/src/test/resources/build/case.json", "mobile/tools/captures/x.py",
               "mobile/contracts/build/x.json"]


def _ignored(path: str) -> bool:
    r = subprocess.run(["git", "check-ignore", "--no-index", "-q", path], capture_output=True)
    assert r.returncode in (0, 1), r.stderr
    return r.returncode == 0


@pytest.mark.parametrize("path", IGNORED)
def test_build_outputs_stay_ignored(path):
    assert _ignored(path)


@pytest.mark.parametrize("path", NOT_IGNORED)
def test_same_named_source_folders_are_not_hidden(path):
    assert not _ignored(path)
