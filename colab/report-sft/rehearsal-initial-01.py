import hashlib, os, subprocess, sys, time
p = '<DRIVE_WORK>/llm/l1/inputs/L1c_COLAB_BOOTSTRAP.py'
try:
    for _ in range(90):
        if os.path.exists(p): break
        time.sleep(10)
    h = hashlib.sha256(open(p, 'rb').read()).hexdigest(); print('BOOT_SHA', h, flush=True)
    if h != '5c7983b05aae7fd19da5f24529b733d9223b7a07d20a5f753ce735ef10cebb02':
        raise RuntimeError('BOOT_SHA 불일치')
    proc = subprocess.Popen([sys.executable, '-u', p], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end='', flush=True)
    print('L1_WRAPPER_EXIT', proc.wait(), flush=True)
except Exception as e:
    print('L1_WRAPPER_ERR', type(e).__name__, e, flush=True)
