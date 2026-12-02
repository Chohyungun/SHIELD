import pathlib
hf = pathlib.Path('/content/hf/qwen3.5-2b-15852e8c16360a2fea060d615a32b45270f8a8fc')
runc = pathlib.Path('/content/nova508_l1/rehearsal-20261130c')
print('SNAP_EXISTS', hf.exists(), '| RUNC_EXISTS', runc.exists())
if hf.exists():
    keep = hf.with_name(hf.name + '.runb-keep')
    if keep.exists():
        print('KEEP_ALREADY_EXISTS — 멈춤')
    else:
        hf.rename(keep); print('RENAMED_TO', keep)
print('HF_DIR', sorted(p.name for p in pathlib.Path('/content/hf').iterdir()))
