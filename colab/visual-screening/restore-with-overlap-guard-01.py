from pathlib import Path
import hashlib
_v4 = Path(PARAMS['colab_vlm_dir'] + '/V_C4_r4_스크래치셀_20261108.py').read_bytes()
assert hashlib.sha256(_v4).hexdigest() == '9416605787493c967a81dea3e1ead6e7cd9fa6b68910f270a1faa7d57c1b3cd2', '스크래치 셀 해시 불일치'
exec(compile(_v4.decode('utf-8'), '<V_C4_r4>', 'exec'))
