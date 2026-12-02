from pathlib import Path
import hashlib
_pb2 = Path(PARAMS['colab_vlm_dir'] + '/V_pilot_B2_이어실행셀_20261108_r2.py').read_bytes()
assert hashlib.sha256(_pb2).hexdigest() == '6f07ddbae52c995b51a4b0dd776dda0a0a532aa5ab53a205a56718ded6670986', '셀 B2 r2 해시 불일치'
exec(compile(_pb2.decode('utf-8'), '<V_pilot_B2r2>', 'exec'))
