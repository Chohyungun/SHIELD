from pathlib import Path
import hashlib
_pd3 = Path(PARAMS['colab_vlm_dir'] + '/V_pilot_D3_잘림통계셀_20261108.py').read_bytes()
assert hashlib.sha256(_pd3).hexdigest() == '55087fad770f39e02f9a46fc980c9c7e99ffc7776b7bb0e021ed7159a0124155', '셀 D3 해시 불일치'
exec(compile(_pd3.decode('utf-8'), '<V_pilot_D3>', 'exec'))
