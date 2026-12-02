import hashlib, os, subprocess, sys, time
base = '<DRIVE_WORK>/llm/l1/inputs/'
need = {'L1d2_COLAB_BOOTSTRAP.py': 'aefd43d91e6ea936c5cac21a74f56a91280fd1b5297e98f6c542322fd0ed9c12',
        'L1d2_SOURCE_c1bcad9.zip': 'c8de6f3296857bb9ec46c6daf423f8c66d907d2c8ce1b83cb003d261b3f11bf6',
        'L1d_DATA_20261130.zip': '73b783fa8d86a88689e84633a60ffd547354b540407ddb8b1ad293e694c62408'}
try:
    for _ in range(150):
        if all(os.path.exists(base + n) for n in need): break
        time.sleep(10)
    for n, pin in need.items():
        h = hashlib.sha256(open(base + n, 'rb').read()).hexdigest(); print('INPUT_SHA', n, h, flush=True)
        if h != pin: raise RuntimeError('SHA 불일치 ' + n)
    proc = subprocess.Popen([sys.executable, '-u', base + 'L1d2_COLAB_BOOTSTRAP.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end='', flush=True)
    print('L1_WRAPPER_EXIT', proc.wait(), flush=True)
except Exception as e:
    print('L1_WRAPPER_ERR', type(e).__name__, e, flush=True)
