from pathlib import Path
import hashlib
_pb = Path(PARAMS['colab_vlm_dir'] + '/V_pilot_B_유료셀_20261108.py').read_bytes()
assert hashlib.sha256(_pb).hexdigest() == '68b73b32292614e3d5421fc69c97e43a98129599e85ec4f07a71f8e7f651937d', '셀 B 해시 불일치'
exec(compile(_pb.decode('utf-8'), '<V_pilot_B>', 'exec'))
