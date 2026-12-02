import hashlib, os, subprocess, sys, time
base = '<DRIVE_WORK>/llm/l1/inputs/'
need = {'L1d4_COLAB_BOOTSTRAP.py': '7b3e7bd186ac79a99f2453a9ba19ea5617fc41fa04c110c49bdf427325dc58a3',
        'L1d4_SOURCE_891000d.zip': '172956f8835b2d421347459e243a7cd6691b8ddd083f9b71449823f8f69e623d',
        'L1d_DATA_20261130.zip': '73b783fa8d86a88689e84633a60ffd547354b540407ddb8b1ad293e694c62408'}
try:
    for _ in range(150):
        if all(os.path.exists(base + n) for n in need): break
        time.sleep(10)
    for n, pin in need.items():
        h = hashlib.sha256(open(base + n, 'rb').read()).hexdigest(); print('INPUT_SHA', n, h, flush=True)
        if h != pin: raise RuntimeError('SHA 불일치 ' + n)
    proc = subprocess.Popen([sys.executable, '-u', base + 'L1d4_COLAB_BOOTSTRAP.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end='', flush=True)
    print('L1_WRAPPER_EXIT', proc.wait(), flush=True)
except Exception as e:
    print('L1_WRAPPER_ERR', type(e).__name__, e, flush=True)
