import hashlib, os, subprocess, sys, time
base = '<DRIVE_WORK>/llm/l1/inputs/'
need = {'L1d5_COLAB_BOOTSTRAP.py': 'f0ee0f867bcbccfc618915e42a66cefa88b4ee43d37736e071c67088a95eb006',
        'L1d5_SOURCE_003aba5.zip': '9d60a2216e6755303d47cbdfa15cc20522c8266f260236bda90d379c3420c615',
        'L1d_DATA_20261130.zip': '73b783fa8d86a88689e84633a60ffd547354b540407ddb8b1ad293e694c62408'}
try:
    for _ in range(150):
        if all(os.path.exists(base + n) for n in need): break
        time.sleep(10)
    for n, pin in need.items():
        h = hashlib.sha256(open(base + n, 'rb').read()).hexdigest(); print('INPUT_SHA', n, h, flush=True)
        if h != pin: raise RuntimeError('SHA 불일치 ' + n)
    proc = subprocess.Popen([sys.executable, '-u', base + 'L1d5_COLAB_BOOTSTRAP.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end='', flush=True)
    print('L1_WRAPPER_EXIT', proc.wait(), flush=True)
except Exception as e:
    print('L1_WRAPPER_ERR', type(e).__name__, e, flush=True)
