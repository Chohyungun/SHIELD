import hashlib, os, subprocess, sys, time
base = '<DRIVE_WORK>/llm/l1/inputs/'
need = {'L1f_EVAL_BOOTSTRAP.py': 'b8c865435b3d3ceda941eb7f27697443f549b131caf15bacf27290ca352291e2',
        'L1f_EVAL_SOURCE_7208655.zip': 'de005b6ef3804fba9704e61637ac506adf56ac78179f76bcb12bbee25f8ecc79',
        'L1d_DATA_20261130.zip': '73b783fa8d86a88689e84633a60ffd547354b540407ddb8b1ad293e694c62408'}
try:
    for _ in range(150):
        if all(os.path.exists(base + n) for n in need): break
        time.sleep(10)
    for n, pin in need.items():
        h = hashlib.sha256(open(base + n, 'rb').read()).hexdigest(); print('INPUT_SHA', n, h, flush=True)
        if h != pin: raise RuntimeError('SHA 불일치 ' + n)
    proc = subprocess.Popen([sys.executable, '-u', base + 'L1f_EVAL_BOOTSTRAP.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end='', flush=True)
    print('L1_WRAPPER_EXIT', proc.wait(), flush=True)
except Exception as e:
    print('L1_WRAPPER_ERR', type(e).__name__, e, flush=True)
