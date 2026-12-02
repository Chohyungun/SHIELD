import hashlib, runpy, time, os
p = '<DRIVE_WORK>/llm/l1/inputs/L1c_COLAB_BOOTSTRAP.py'
for _ in range(90):
    if os.path.exists(p): break
    time.sleep(10)
h = hashlib.sha256(open(p, 'rb').read()).hexdigest(); print('BOOT_SHA', h, flush=True)
assert h == '5c7983b05aae7fd19da5f24529b733d9223b7a07d20a5f753ce735ef10cebb02'
runpy.run_path(p, run_name='__main__')
