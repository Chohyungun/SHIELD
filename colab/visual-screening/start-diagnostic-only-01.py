from pathlib import Path
import hashlib
_pb3 = Path(PARAMS['colab_vlm_dir'] + '/V_pilot_B3_진단전용셀_20261108.py').read_bytes()
assert hashlib.sha256(_pb3).hexdigest() == '0d88db3ec744919a1a2d5eae3665e14ed500a6e09764ffca10c1a76288ed6620', '셀 B3 해시 불일치'
exec(compile(_pb3.decode('utf-8'), '<V_pilot_B3>', 'exec'))
