import sys, os, shutil, subprocess
print('KERNEL', sys.version.replace('\n', ' '), sys.executable)
print('COLAB_RELEASE_TAG', os.environ.get('COLAB_RELEASE_TAG'))
print('VENV', os.environ.get('VIRTUAL_ENV'), 'PATH_HEAD', os.environ.get('PATH', '').split(':')[:4])
for exe in ('/usr/bin/python3', '/usr/local/bin/python3', shutil.which('python3') or ''):
    if exe and os.path.exists(exe):
        print('EXE', exe, subprocess.run([exe, '--version'], capture_output=True, text=True).stdout.strip())
print('DISK_FREE_GB', round(shutil.disk_usage('/content').free / 1024**3, 1))
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip())
