from pathlib import Path
import hashlib, json
_resume_bytes = Path('<DRIVE_WORK>/llm/LLM_1109_Colab_smoke_rev4_resume.ipynb').read_bytes()
assert hashlib.sha256(_resume_bytes).hexdigest() == '90cc6e217b0973f613d685f6f734a2f4755f76cb240e81674cef19a3ba710245', '재개 노트북 해시 불일치'
exec(compile(''.join(json.loads(_resume_bytes)['cells'][1]['source']), '<verified-resume-cell>', 'exec'))
