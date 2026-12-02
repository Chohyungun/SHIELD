from pathlib import Path
import hashlib
_pa2 = Path(PARAMS['colab_vlm_dir'] + '/V_pilot_A2_이어받기셀_20261108.py').read_bytes()
assert hashlib.sha256(_pa2).hexdigest() == '1f28a22ca5ceecba6e9201253c8d19311606e8fb811feea5d7684156726fbceb', '셀 A2 해시 불일치'
exec(compile(_pa2.decode('utf-8'), '<V_pilot_A2>', 'exec'))
