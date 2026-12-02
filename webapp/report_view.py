"""저장된 보고서의 Markdown에서 문단, 목록, 표를 읽어 화면에 표시한다.

표시용 블록은 Jinja에서 이스케이프한다. 저장된 보고서 수정 이력은 그대로 사용한다.
"""
from __future__ import annotations

import re

SYSTEM_GENERATORS = frozenset({'template_v1', 'template_v02'})

COPY = {
    "미상 — 출처가 확인된 원인 자료 없음": "원인 미확인(근거 자료 없음)",
    "보류 — 출처가 확인된 조치 후보 없음": "조치 보류(근거 자료 없음)",
    "확인되지 않은 맥락: 도료 종류 · 도막 두께 · 습도 · 표면 처리.":
        "미확인 정보: 도료 종류 · 도막 두께 · 습도 · 표면 처리",
    "RGB 영상만으로 시공 원인을 확정하지 않는다.": "영상만으로 시공 원인 확정 불가",
    "같은 구역을 다른 각도에서 다시 촬영할지 검토": "같은 구역의 다른 각도 촬영 검토",
    "원본 이미지 확인 필요(서버에 이미지 없음)": "원본 이미지 확인(서버 미전송)",
    "판독 보류 — 재촬영 · 육안 확인 뒤 작성": "판독 보류 · 재촬영 및 육안 확인 후 작성",
}


def polish(text: str) -> str:
    lines = []
    for line in text.splitlines(keepends=True):
        if "(출처 " not in line:
            for source, target in COPY.items():
                line = line.replace(source, target)
        lines.append(line)
    return "".join(lines)


def _cells(line: str) -> list[str]:
    return [cell.strip().replace(r"\|", "|")
            for cell in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def blocks(text: str, *, system: bool = False) -> list[dict]:
    """HTML·링크를 실행하지 않는다. 값은 Jinja 기본 이스케이프로 출력한다."""
    lines = (polish(text) if system else text).splitlines()
    result = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith('|') and i + 1 < len(lines) and re.fullmatch(r'[\s|:\-]+', lines[i + 1]):
            header = _cells(line)
            rows = []
            i += 2
            while i < len(lines) and lines[i].strip().startswith('|'):
                rows.append(_cells(lines[i]))
                i += 1
            result.append({'kind': 'table', 'header': header, 'rows': rows})
        elif line.startswith('- '):
            items = []
            while i < len(lines) and lines[i].strip().startswith('- '):
                items.append(lines[i].strip()[2:])
                i += 1
            result.append({'kind': 'list', 'items': items})
        else:
            paragraph = [line]
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].strip().startswith(('- ', '|')):
                paragraph.append(lines[i].strip())
                i += 1
            result.append({'kind': 'paragraph', 'text': '\n'.join(paragraph)})
    return result


def present(rep: dict | None, event_ctx: dict, original: dict | None = None,
            facts: dict | None = None) -> dict:
    dets = event_ctx['dets']
    counts = {}
    for det in dets:
        item = counts.setdefault(det['class_index'], {'name': det['name'], 'count': 0, 'score': 0})
        item['count'] += 1
        item['score'] = max(item['score'], det['score'])
    rev = rep.get('revision') if rep else None
    inherited = {k: (rev['generator'] in SYSTEM_GENERATORS or
                     (original is not None and k in original and
                      blocks(v) == blocks(original[k])))
                 for k, v in rev['sections'].items()} if rev else {}
    classes = sorted(counts.values(), key=lambda item: (-item['count'], item['name']))
    largest = max((item['count'] for item in classes), default=1)
    for item in classes:
        item['bar_width'] = round(item['count'] / largest * 280, 2)
    source_rows = []
    for item in (facts or {}).get('classes', []):
        row = {'name': item['name']}
        for kind in ('causes', 'actions'):
            candidates = []
            for value in item.get(kind, []):
                text, marker, citation = value.partition(' (출처 ')
                candidates.append({'text': text, 'citation': '출처 ' + citation if marker else '',
                                   'synthetic': '[합성 항목]' in value})
            row[kind] = candidates
        source_rows.append(row)
    return {
        'model_observations': inherited.get('observations', False),
        'system_sections': inherited,
        'count': len(dets), 'class_count': len(counts), 'classes': classes,
        'score_points': sorted(dets, key=lambda d: (-d['score'], d['idx']))[:24],
        'sources': source_rows,
        'source_count': sum(len(row['causes']) + len(row['actions']) for row in source_rows),
        'score': max((d['score'] for d in dets), default=None),
        'sections': {k: blocks(v, system=inherited[k])
                     for k, v in rev['sections'].items()} if rev else {},
    }
