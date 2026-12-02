import hashlib, os, subprocess, sys, time
base = '<DRIVE_WORK>/llm/l1/inputs/'
need = {'L1d3_COLAB_BOOTSTRAP.py': 'bf340288f0f42357c6bfe084979ba08418ab6edcba9e3b558fc86d6178616116',
        'L1d3_SOURCE_b90360e.zip': 'dac5f081fbe6fda1b7d0f27acc08eb1b99a5a7757b0bba7833ef202ff0bc2c04',
        'L1d_DATA_20261130.zip': '73b783fa8d86a88689e84633a60ffd547354b540407ddb8b1ad293e694c62408'}
try:
    for _ in range(150):
        if all(os.path.exists(base + n) for n in need): break
        time.sleep(10)
    for n, pin in need.items():
        h = hashlib.sha256(open(base + n, 'rb').read()).hexdigest(); print('INPUT_SHA', n, h, flush=True)
        if h != pin: raise RuntimeError('SHA 불일치 ' + n)
    proc = subprocess.Popen([sys.executable, '-u', base + 'L1d3_COLAB_BOOTSTRAP.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end='', flush=True)
    print('L1_WRAPPER_EXIT', proc.wait(), flush=True)
except Exception as e:
    print('L1_WRAPPER_ERR', type(e).__name__, e, flush=True)
