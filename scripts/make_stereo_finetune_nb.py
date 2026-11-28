"""Generate colab/finetune_stereo.ipynb (stereo head fine-tune from a v2 or released checkpoint).

    python scripts/make_stereo_finetune_nb.py
"""

from pathlib import Path

import nbformat as nbf

BRANCH = "fix-stereo-supervision"
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(f"""
# Stereo head fine-tune: does supervising the stereo head help stereo accuracy?

**Runtime → Change runtime type → A100 GPU (High-RAM), then Runtime → Run all.**

Colab: https://colab.research.google.com/github/yaniguan/ouroboros-ocsr/blob/{BRANCH}/colab/finetune_stereo.ipynb

Issue #142: before the fix, the Trainer never passed `stereo_targets` to the loss, so the
2D stereo head got no gradient. This notebook fine-tunes **one** checkpoint with the head
switched on and the fixed Trainer, on the same data recipe as `colab/finetune_v2.ipynb`
(VERDICT-PMC real rows at 70% + real-style ZINC250k synthetic rows, R-groups p=0.5, no rotation
augmentation, bf16), and reports:

* per-step **token loss** and **stereo loss** (`loss_curve.csv`, `loss_curve.png`), plus a held-out
  stereo loss and peak hit rate on fixed synthetic val rows;
* greedy accuracy **before and after** fine-tuning on PMC val (963), dev-test `subset100` (298)
  and `frozen-test-v2` (300): exact, InChIKey, `has_stereo` exact and stereo-only accuracy
  (`has_stereo` exact / `has_stereo` exact-without-stereo, i.e. stereo right given the graph is right);
* profiling: throughput, step-time breakdown, GPU memory and utilization, torch profiler trace.

What the stereo loss can and cannot do: the head predicts heatmaps of R/S centers, wedge bonds and
E/Z bonds from encoder features; it does not feed the decoder. It can only help the SMILES through
shared encoder features. `STEREO_TOKEN_WEIGHT` up-weights `@`, `@@`, `/`, `\\` in the token loss,
which acts on the decoder directly. Real figures have no 2D atom positions, so the heatmap loss
is applied to synthetic rows only (about 30% of each batch).

`INIT` picks the starting weights. `v2-A-selected` / `v2-C-selected` are the fine-tune v2
checkpoints behind the 46.7% `frozen-test-v2` result; they are not published and are read from
`V2_RUN_DIR` on this Drive. `released-A` is the public v0.1.0-alpha arm A. `released-C-pure` is an
inference export with expanded filters: training it updates those filters freely, so exact C4
equivariance is not kept (use it only as a quick check).

Synthetic shards are rebuilt (not reused from the v2 cache): new shards store the drawn MolBlock,
so heatmap targets match the picture exactly. Shards without it re-draw the label SMILES, and that
layout can come out flipped.

**Note on `frozen-test-v2`:** `benchmarks/frozen-test-v2/README.md` says to score it at most once
per release. Set `EVAL_FROZEN_V2 = False` to keep it untouched and compare on PMC val and
`subset100` only. Nothing here is committed or uploaded anywhere except your Drive.

**Runtime estimate (A100-40GB):** install ~10–15 min; PMC data ~5–10 min (restored from the v2
Drive cache when present); 30k synthetic images ~15–25 min (cached on Drive after the first run);
6,000 steps × batch 32 ~20–35 min (stereo targets are drawn with RDKit in the data workers);
validation 13 × 963 images ~10 min; before/after evaluation ~10 min; profiling ~5 min.
Total about 1.5–2 h. Re-running after a disconnect restores data from Drive and resumes training.
""")

code(f"""
#@title Settings {{ display-mode: "form" }}
import os, sys, json, shutil, subprocess, time, hashlib, datetime
from pathlib import Path
from google.colab import drive

drive.mount('/content/drive')
BRANCH = '{BRANCH}'  #@param {{type:"string"}}
INIT = 'v2-A-selected'  #@param ["v2-A-selected", "v2-C-selected", "released-A", "released-C-pure"]
V2_RUN_DIR = '/content/drive/MyDrive/ouroboros-ocsr_runs/finetune_v2_oct30'  #@param {{type:"string"}}
STEPS = 6000  #@param {{type:"integer"}}
BATCH = 32  #@param {{type:"integer"}}
LR = 1e-5  #@param {{type:"number"}}
WARMUP = 200  #@param {{type:"integer"}}
REAL_FRACTION = 0.7  #@param {{type:"number"}}
LABEL_SMOOTHING = 0.05  #@param {{type:"number"}}
STEREO_LOSS_WEIGHT = 0.5  #@param {{type:"number"}}
STEREO_TOKEN_WEIGHT = 2.5  #@param {{type:"number"}}
N_SYNTH = 30000  #@param {{type:"integer"}}
LOG_EVERY = 50  #@param {{type:"integer"}}
VAL_EVERY = 500  #@param {{type:"integer"}}
PATIENCE = 6  #@param {{type:"integer"}}
EVAL_FROZEN_V2 = True  #@param {{type:"boolean"}}
RUN_NAME = 'stereo_fix_' + datetime.date.today().strftime('%Y%m%d')  #@param {{type:"raw"}}

REPO = Path('/content/ouroboros-ocsr')
DRIVE_ROOT = Path('/content/drive/MyDrive/ouroboros_runs') / RUN_NAME
DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
DATA = Path('/content/data')
PY = '/content/venv-stereo/bin/python'
N_VALIDATION = 963
os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                  MPLBACKEND='Agg', MPLCONFIGDIR='/tmp/mpl-stereo', PYTHONUNBUFFERED='1')
(DRIVE_ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(DRIVE_ROOT / 'settings.json').write_text(json.dumps({{k: v for k, v in dict(
    BRANCH=BRANCH, INIT=INIT, V2_RUN_DIR=V2_RUN_DIR, STEPS=STEPS, BATCH=BATCH, LR=LR,
    WARMUP=WARMUP, REAL_FRACTION=REAL_FRACTION, LABEL_SMOOTHING=LABEL_SMOOTHING,
    STEREO_LOSS_WEIGHT=STEREO_LOSS_WEIGHT, STEREO_TOKEN_WEIGHT=STEREO_TOKEN_WEIGHT,
    N_SYNTH=N_SYNTH, LOG_EVERY=LOG_EVERY, VAL_EVERY=VAL_EVERY, PATIENCE=PATIENCE,
    EVAL_FROZEN_V2=EVAL_FROZEN_V2, RUN_NAME=RUN_NAME).items()}}, indent=1))

def stage(name, **info):
    with (DRIVE_ROOT / 'logs' / 'progress.jsonl').open('a') as f:
        f.write(json.dumps(dict(stage=name, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                **info)) + '\\n')

def shell(args, cwd=None, check=True, log=None):
    \"\"\"Run a command and stream its output; the full output is kept in ``log`` on Drive.\"\"\"
    args = [str(x) for x in args]
    log = Path(log or DRIVE_ROOT / 'logs' / f"cmd-{{time.strftime('%Y%m%d-%H%M%S')}}-{{time.time_ns() % 10**6}}.log")
    with open(log, 'a') as stream:
        stream.write(time.strftime('[%Y-%m-%dT%H:%M:%S] $ ') + ' '.join(args) + '\\n')
        proc = subprocess.Popen(args, cwd=str(cwd) if cwd else None, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors='replace', bufsize=1)
        for line in proc.stdout:
            print(line, end='')
            stream.write(line)
        proc.wait()
        stream.write(f'\\n[exit status {{proc.returncode}}]\\n')
    if proc.returncode != 0 and check:
        raise subprocess.CalledProcessError(proc.returncode, args)
    return subprocess.CompletedProcess(args, proc.returncode)

def run(*args, check=True, log=None):
    return shell([PY, *args], cwd=REPO, check=check, log=log)

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def restore_or_build(local, cached, build):
    \"\"\"Copy a finished artifact back from Drive, otherwise build it and cache it on Drive.\"\"\"
    local, cached = Path(local), Path(cached)
    if (cached / 'DONE').exists():
        if not (local / 'DONE').exists():
            shutil.rmtree(local, ignore_errors=True)
            shutil.copytree(cached, local)
        print('restored', local, 'from', cached)
        return
    shutil.rmtree(local, ignore_errors=True)
    build()
    (local / 'DONE').write_text(time.strftime('%Y-%m-%dT%H:%M:%S') + '\\n')
    shutil.rmtree(cached, ignore_errors=True)
    shutil.copytree(local, cached)

T_START = time.perf_counter()
TIMINGS = {{}}
shell(['nvidia-smi'])
if not REPO.exists():
    shell(['git', 'clone', 'https://github.com/yaniguan/ouroboros-ocsr.git', REPO])
shell(['git', 'fetch', 'origin', BRANCH], cwd=REPO)
shell(['git', 'checkout', '-B', BRANCH, f'origin/{{BRANCH}}'], cwd=REPO)
revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
(DRIVE_ROOT / 'source_revision.txt').write_text(revision + '\\n')
print('Source:', revision, '| run folder:', DRIVE_ROOT)
stage('setup')
""")

md("## Install (Python 3.11 venv, pinned requirements) and get the starting checkpoint")

code("""
stage('install')
t0 = time.perf_counter()
if not shutil.which('gfortran'):  # escnn (arm C) needs it at build time
    shell(['apt-get', '-qq', 'update'])
    shell(['apt-get', '-qq', 'install', '-y', 'gfortran'])
shell([sys.executable, '-m', 'pip', 'install', '-q', 'uv'])
uv = shutil.which('uv')
if not Path(PY).exists():
    shell([uv, 'venv', '--python', '3.11', '--python-preference', 'only-managed',
           str(Path(PY).parent.parent)])
shell([uv, 'pip', 'install', '--python', PY, '-r', REPO / 'requirements.txt'])
shell([uv, 'pip', 'install', '--python', PY, '--no-deps', '-e', REPO])
shell([uv, 'pip', 'install', '--python', PY, 'pyarrow', 'matplotlib'])
run('-c', "import torch, rdkit; print(torch.__version__, rdkit.__version__); "
          "assert torch.cuda.is_available(), 'Select a GPU runtime'; "
          "print(torch.cuda.get_device_name(), 'bf16:', torch.cuda.is_bf16_supported())")
with (DRIVE_ROOT / 'environment.txt').open('w') as stream:
    subprocess.run([uv, 'pip', 'freeze', '--python', PY], stdout=stream, check=True)
os.environ['OUROBOROS_NUM_WORKERS'] = '0'   # tests only
run('-m', 'pytest', '-q', 'tests/test_stereo_loss_logging.py',
    'tests/test_stereo_long_decoder_and_param_parity.py', 'tests/test_real_finetune.py')
del os.environ['OUROBOROS_NUM_WORKERS']

if INIT.startswith('v2-'):
    arm = INIT.split('-')[1]
    src = Path(V2_RUN_DIR) / f'{arm}-selected.pt'
    assert src.is_file(), (f'{src} not found. The fine-tune v2 checkpoints live only on the Drive '
                           'that ran colab/finetune_v2.ipynb; set V2_RUN_DIR or pick a released INIT.')
    INIT_CKPT = Path('/content/init') / f'{arm}-selected.pt'
    INIT_CKPT.parent.mkdir(exist_ok=True)
    if not INIT_CKPT.exists():
        shutil.copy2(src, INIT_CKPT)
elif INIT == 'released-A':
    run('-m', 'ouroboros.weights', 'fetch', '--arm', 'A')
    INIT_CKPT = REPO / 'checkpoints/ouroboros-A.pt'
else:
    run('-m', 'ouroboros.weights', 'fetch', '--arm', 'C-pure')
    INIT_CKPT = REPO / 'checkpoints/ouroboros-C-pure.pt'
assert INIT_CKPT.is_file(), INIT_CKPT
print('starting checkpoint:', INIT_CKPT, sha256(INIT_CKPT))
(DRIVE_ROOT / 'init_checkpoint.json').write_text(json.dumps(
    {'init': INIT, 'path': str(INIT_CKPT), 'sha256': sha256(INIT_CKPT)}, indent=1))
TIMINGS['install_s'] = round(time.perf_counter() - t0, 1)
""")

md("""
## Test sets and their exclusion keys

`subset100` (dev-test, 298 images, seed 0) and `frozen-test-v2` (300 images from the committed
manifest; SHA-256 checked by the fetch script). Both come from the public HF dataset
`Keylab/OCSR-Benchmarks`. Every molecule in either set is excluded from training data.
""")

code("""
stage('test_sets')
t0 = time.perf_counter()
V2_CACHE = Path(V2_RUN_DIR) / 'cache'
def build_subset100():
    run('scripts/fetch_real_subset.py', '--sets', 'USPTO', 'UOB', 'ACS', '--n', '100',
        '--seed', '0', '--out', 'real_data/subset100')
    run('scripts/ingest_real.py', '--manifest', 'real_data/subset100/manifest.csv',
        '--out', DATA / 'real/subset100')
    shutil.copy2(REPO / 'real_data/subset100/manifest.csv', DATA / 'real/subset100/manifest.csv')
subset_cache = V2_CACHE / 'subset100' if (V2_CACHE / 'subset100/DONE').exists() else DRIVE_ROOT / 'cache/subset100'
restore_or_build(DATA / 'real/subset100', subset_cache, build_subset100)
SUBSET = DATA / 'real/subset100'

def build_frozen():
    run('scripts/fetch_real_subset.py', '--from-manifest', 'benchmarks/frozen-test-v2/manifest.csv',
        '--out', 'real_data/frozen_test_v2')
    run('scripts/ingest_real.py', '--manifest', 'real_data/frozen_test_v2/manifest.csv',
        '--out', DATA / 'real/frozen_test_v2')
restore_or_build(DATA / 'real/frozen_test_v2', DRIVE_ROOT / 'cache/frozen_test_v2', build_frozen)
FROZEN = DATA / 'real/frozen_test_v2'

run('scripts/check_leakage.py', '--eval', f'subset100={SUBSET}:test', f'frozen_test_v2={FROZEN}:test',
    '--dump-eval-keys', '/content/eval_keys.txt')
shutil.copy2('/content/eval_keys.txt', DRIVE_ROOT / 'eval_keys.txt')
TIMINGS['test_sets_s'] = round(time.perf_counter() - t0, 1)
""")

md("""
## Real rows: VERDICT-PMC (HF `yaniguan/ocsr-dataset`, CC-BY-NC) — restored from the v2 cache

The v2 cache was built with only the `subset100` keys removed; the leakage gate below also
checks it against `frozen-test-v2` and stops on any overlap. Without a cache it is rebuilt with
both key sets removed.
""")

code("""
stage('pmc_data')
t0 = time.perf_counter()
def build_pmc():
    import urllib.request
    repo = 'yaniguan/ocsr-dataset'
    info = json.load(urllib.request.urlopen(f'https://huggingface.co/api/datasets/{repo}'))
    rev = info['sha']
    tree = json.load(urllib.request.urlopen(f'https://huggingface.co/api/datasets/{repo}/tree/{rev}/data'))
    hf = Path('/content/hf_pmc')
    hf.mkdir(parents=True, exist_ok=True)
    receipt = {'repo': repo, 'revision': rev, 'files': {}}
    for f in sorted(x['path'] for x in tree if x['path'].endswith('.parquet')):
        dst = hf / Path(f).name
        if not dst.exists():
            urllib.request.urlretrieve(f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{f}', dst)
        receipt['files'][f] = sha256(dst)
    run('scripts/prepare_pmc.py', '--parquet', hf, '--out', '/content/pmc_prep',
        '--exclude-keys', '/content/eval_keys.txt', '--max-len', '128')
    run('scripts/ingest_real.py', '--manifest', '/content/pmc_prep/manifest.csv', '--out', DATA / 'real/pmc')
    shutil.copy2('/content/pmc_prep/prepare_stats.json', DATA / 'real/pmc/prepare_stats.json')
    (DATA / 'real/pmc/source_receipt.json').write_text(json.dumps(receipt, indent=1))
pmc_cache = V2_CACHE / 'pmc' if (V2_CACHE / 'pmc/DONE').exists() else DRIVE_ROOT / 'cache/pmc'
restore_or_build(DATA / 'real/pmc', pmc_cache, build_pmc)
PMC = DATA / 'real/pmc'
pmc_ingest = json.loads((PMC / 'ingest_stats.json').read_text())
print('PMC rows:', pmc_ingest['written'], '| from', pmc_cache)
TIMINGS['pmc_s'] = round(time.perf_counter() - t0, 1)
""")

md("""
## Real-style synthetic shards, rebuilt so each row stores its drawn MolBlock

Same recipe as v2 (ZINC250k, R-group/abbreviation substitution p=0.5, real-style degradation,
max 128 tokens, 40% stereo rows), test molecules excluded, `N_SYNTH` rows.
""")

code("""
stage('synthetic')
t0 = time.perf_counter()
def build_synth():
    run('scripts/build_dataset.py', '--out', DATA / 'synth-stereo', '--sources', 'zinc250k',
        '--cache', '/content/data_cache', '--train-size', str(N_SYNTH), '--val-size', '600',
        '--test-size', '200', '--workers', str(os.cpu_count() or 2), '--seed', '29',
        '--exclude-keys', '/content/eval_keys.txt', '--rgroup-probability', '0.5',
        '--real-style', '--max-tokens', '128')
restore_or_build(DATA / 'synth-stereo', DRIVE_ROOT / f'cache/synth-stereo-{N_SYNTH}', build_synth)
SYNTH = DATA / 'synth-stereo/shards'
run('-c', f"from ouroboros.data.loader import ShardDataset; d = ShardDataset('{SYNTH}', 'train'); "
          "m = d.meta(0); assert 'molblock' in m, 'shards lack molblock: rebuild with this branch'; "
          "print(len(d), 'synthetic train rows with drawn MolBlocks')")
TIMINGS['synthetic_s'] = round(time.perf_counter() - t0, 1)
""")

md("## Leakage gate (stops the notebook on any overlap)")

code("""
stage('leakage_gate')
leak = run('scripts/check_leakage.py', '--eval', f'subset100={SUBSET}:test', f'frozen_test_v2={FROZEN}:test',
           '--train', f'pmc_train={PMC}:train', f'pmc_val={PMC}:val', f'synth_train={SYNTH}:train',
           f'synth_val={SYNTH}:val', '--fail-on-connectivity', '--json', DRIVE_ROOT / 'leakage.json',
           check=False)
LEAKAGE = json.loads((DRIVE_ROOT / 'leakage.json').read_text())
if leak.returncode != 0 or any(r['overlap_inchikey'] or r['overlap_connectivity'] for r in LEAKAGE):
    raise SystemExit('LEAKAGE between a test set and training/selection data: stopping')
print('leakage gate passed')
""")

md("""
## Config: starting checkpoint's architecture + fresh stereo head, append-only vocabulary
""")

code("""
stage('prepare_config')
RUN_DIR = DRIVE_ROOT / 'run'
sets = [f'train.lr={LR}', f'train.steps={STEPS}', f'train.batch_size={BATCH}',
        f'train.warmup={WARMUP}', f'train.label_smoothing={LABEL_SMOOTHING}',
        f'train.log_every={LOG_EVERY}', f'train.ckpt_every={VAL_EVERY}',
        f'train.stereo_token_weight={STEREO_TOKEN_WEIGHT}', 'train.stereo_probe_samples=256',
        f'train.stereo_probe_root={SYNTH}', f'model.stereo_head.loss_weight={STEREO_LOSS_WEIGHT}',
        f'data.real_fraction={REAL_FRACTION}', f'data.synthetic_max_samples={N_SYNTH}',
        f'validation.samples={N_VALIDATION}', f'validation.every={VAL_EVERY}',
        f'validation.patience={PATIENCE}', f'data.num_workers={min(10, os.cpu_count() or 2)}']
args = ['scripts/prepare_real_finetune.py', '--ckpt', INIT_CKPT, '--config', 'configs/finetune-stereo.yaml',
        '--synthetic-root', SYNTH, '--real-root', PMC, '--exclude-keys', '/content/eval_keys.txt',
        '--out-dir', RUN_DIR]
if not (RUN_DIR / 'finetune.yaml').exists():
    run(*args, '--set', *sets)
    probe = run('scripts/benchmark_cuda.py', '--config', RUN_DIR / 'finetune.yaml',
                '--output', RUN_DIR / 'capacity.json', '--steps', '6', '--warmup', '2',
                '--batch', str(BATCH), '--sequence-length', '127', '--precision', 'bf16', check=False)
    if probe.returncode != 0:
        print(f'capacity probe failed at batch {BATCH}; using batch 16')
        sets[2] = 'train.batch_size=16'
        run(*args, '--set', *sets)
import yaml
print(yaml.safe_dump(yaml.safe_load((RUN_DIR / 'finetune.yaml').read_text())['model']))
""")

md("""
## Before: greedy scores of the starting checkpoint
""")

code(r'''
stage('eval_before')
def evaluate(ckpt, prefix, shards, split):
    report = Path(f'{prefix}-report.json')
    if not report.exists():
        t0 = time.perf_counter()
        preds = Path(f'{prefix}-preds.csv')
        run('scripts/predict_real.py', '--ckpt', ckpt, '--beam', '1', '--shards', shards,
            '--split', split, '--out', preds, '--batch-size', '64')
        run('scripts/eval_predictions.py', preds, '--json', report, '--md', f'{prefix}-report.md')
        TIMINGS[Path(prefix).name + '_eval_s'] = round(time.perf_counter() - t0, 1)
    return json.loads(report.read_text())

def metrics(rep):
    g = {x['subset']: x for x in rep['groups']}
    allg, st = g['ALL'], g.get('has_stereo')
    out = {'n': allg['n'], 'exact': allg['exact'], 'inchikey': allg.get('inchikey'),
           'exact_flat': allg['exact_flat']}
    if st:
        k_exact = round(st['exact'] * st['n'])
        k_flat = round(st['exact_flat'] * st['n'])
        out.update(has_stereo_n=st['n'], has_stereo_exact=st['exact'],
                   has_stereo_exact_flat=st['exact_flat'],
                   stereo_only_acc=(k_exact / k_flat) if k_flat else None,
                   stereo_only_counts=f'{k_exact}/{k_flat}')
    return out

EVAL_SETS = {'pmc_val': (PMC, 'val'), 'subset100': (SUBSET, 'test')}
if EVAL_FROZEN_V2:
    EVAL_SETS['frozen_test_v2'] = (FROZEN, 'test')
EVAL_DIR = DRIVE_ROOT / 'eval'
EVAL_DIR.mkdir(exist_ok=True)
RESULTS = {'before': {}, 'after': {}}
for name, (shards, split) in EVAL_SETS.items():
    RESULTS['before'][name] = metrics(evaluate(INIT_CKPT, EVAL_DIR / f'before-{name}', shards, split))
print(json.dumps(RESULTS['before'], indent=1))
''')

md("""
## Fine-tune (resumable). Token loss and stereo loss are logged every `LOG_EVERY` steps
""")

code("""
stage('train')
PROFILING = DRIVE_ROOT / 'profiling'
PROFILING.mkdir(exist_ok=True)
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('profile_train', REPO / 'scripts/profile_train.py')
_pt = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_pt)
DONE_CHECK = r'''
import sys, torch, yaml
from pathlib import Path
d = Path(sys.argv[1])
st = torch.load(d / 'train/ckpt/last.pt', map_location='cpu', weights_only=False)
steps = yaml.safe_load((d / 'finetune.yaml').read_text())['train']['steps']
sys.exit(0 if st['step'] >= steps or (st.get('early_stop') or {}).get('stopped') else 1)
'''
done = (RUN_DIR / 'train/ckpt/last.pt').is_file() and subprocess.run(
    [PY, '-c', DONE_CHECK, str(RUN_DIR)], cwd=REPO).returncode == 0
if not done:
    t0 = time.perf_counter()
    sampler = _pt.start_nvidia_smi(PROFILING / 'nvidia_smi_train.csv')
    try:
        run('-m', 'ouroboros.train', '--config', RUN_DIR / 'finetune.yaml', '--out', RUN_DIR / 'train',
            log=RUN_DIR / 'train_stderr.log')
    finally:
        _pt.stop_nvidia_smi(sampler)
    tf = RUN_DIR / 'train_wall_s.json'
    tf.write_text(json.dumps((json.loads(tf.read_text()) if tf.exists() else [])
                             + [round(time.perf_counter() - t0, 1)]))

# loss curve CSV + plot
import csv
recs = [json.loads(l) for l in (RUN_DIR / 'train/log.jsonl').read_text().splitlines()]
cols = ['step', 'loss', 'token_loss', 'stereo_loss', 'stereo_probe_loss', 'stereo_probe_hit', 'lr', 'img_per_s']
with open(DRIVE_ROOT / 'loss_curve.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(cols)
    for r in recs:
        if 'token_loss' in r:
            w.writerow([r.get(c) for c in cols])
vals = [(r['step'], r['exact']) for r in recs if r.get('event') == 'validation']
with open(DRIVE_ROOT / 'val_exact.csv', 'w', newline='') as f:
    csv.writer(f).writerows([('step', 'pmc_val_exact'), *vals])
import matplotlib.pyplot as plt
rows = [r for r in recs if 'token_loss' in r]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot([r['step'] for r in rows], [r['token_loss'] for r in rows]); ax[0].set_title('train token loss')
ax[1].plot([r['step'] for r in rows], [r['stereo_loss'] for r in rows], label='train (synthetic rows)')
ax[1].plot([r['step'] for r in rows], [r['stereo_probe_loss'] for r in rows], label='held-out synthetic')
ax[1].set_title('stereo head loss'); ax[1].legend()
if vals:
    ax[2].plot(*zip(*vals), marker='o'); ax[2].set_title('PMC val exact (greedy)')
for a in ax:
    a.set_xlabel('step')
fig.tight_layout(); fig.savefig(DRIVE_ROOT / 'loss_curve.png', dpi=120); plt.show()
""")

md("""
## Training profile (step-time breakdown, throughput, GPU memory/util, torch profiler trace)
""")

code("""
stage('profile_train')
if not (PROFILING / 'train_stereo.json').exists():
    res = shell(['timeout', '1200', PY, 'scripts/profile_train.py', '--config', RUN_DIR / 'finetune.yaml',
                 '--out-dir', PROFILING, '--name', 'stereo'], cwd=REPO, check=False,
                log=DRIVE_ROOT / 'logs' / 'profile_train.log')
    if res.returncode != 0:
        print('WARNING: profiling probe failed or timed out; see logs/profile_train.log')
# data-loader only: cost of drawing stereo targets in the workers
LOADER_BENCH = r'''
import json, sys, time, yaml, os
from ouroboros.train.trainer import Trainer
import tempfile
cfg = yaml.safe_load(open(sys.argv[1]))
with tempfile.TemporaryDirectory() as tmp:
    tr = Trainer(cfg, tmp)
    it = iter(tr.loader()); next(it)
    t0 = time.perf_counter(); n = 0
    for _ in range(30):
        n += next(it)['image'].shape[0]
    print(json.dumps({'loader_img_per_s': n / (time.perf_counter() - t0),
                      'num_workers': cfg['data'].get('num_workers'), 'cpus': os.cpu_count()}))
'''
if not (PROFILING / 'loader.json').exists():
    out = subprocess.run([PY, '-c', LOADER_BENCH, str(RUN_DIR / 'finetune.yaml')], cwd=REPO,
                         capture_output=True, text=True)
    print(out.stdout[-2000:], out.stderr[-2000:])
    if out.returncode == 0:
        (PROFILING / 'loader.json').write_text(out.stdout.strip().splitlines()[-1])
""")

md("""
## After: select the best PMC-val checkpoint, score it the same way, compare
""")

code(r'''
stage('eval_after')
import torch
SELECT = r"""
import json, sys, torch
from pathlib import Path
run = Path(sys.argv[1])
st = torch.load(run / 'train/ckpt/last.pt', map_location='cpu', weights_only=False)
es = st['early_stop']
b = torch.load(run / 'train/ckpt' / f"best-step-{es['best_step']:08d}.pt", map_location='cpu', weights_only=False)
torch.save({k: b[k] for k in ('config', 'vocab', 'model', 'step')}, run / 'selected.pt')
print(json.dumps({'best_step': es['best_step'], 'best_val_exact': es['best_score'],
                  'stopped_early': es['stopped'], 'last_step': st['step']}))
"""
sel = subprocess.run([PY, '-c', SELECT, str(RUN_DIR)], cwd=REPO, capture_output=True, text=True, check=True)
SELECTION = json.loads(sel.stdout.strip().splitlines()[-1])
SELECTED = RUN_DIR / 'selected.pt'
print('selected:', SELECTION)
for name, (shards, split) in EVAL_SETS.items():
    RESULTS['after'][name] = metrics(evaluate(SELECTED, EVAL_DIR / f'after-{name}', shards, split))
# the last checkpoint too, in case selection on val exact picked an early step
LAST_SLIM = RUN_DIR / 'last_slim.pt'
if not LAST_SLIM.exists():
    subprocess.run([PY, '-c', "import torch,sys; s=torch.load(sys.argv[1],map_location='cpu',weights_only=False); "
                    "torch.save({k: s[k] for k in ('config','vocab','model','step')}, sys.argv[2])",
                    str(RUN_DIR / 'train/ckpt/last.pt'), str(LAST_SLIM)], cwd=REPO, check=True)
RESULTS['after_last_step'] = {name: metrics(evaluate(LAST_SLIM, EVAL_DIR / f'last-{name}', shards, split))
                              for name, (shards, split) in EVAL_SETS.items()}

prof = json.loads((PROFILING / 'train_stereo.json').read_text()) if (PROFILING / 'train_stereo.json').exists() else None
SUMMARY = {'run_name': RUN_NAME, 'branch': BRANCH, 'revision': revision, 'init': INIT,
           'init_checkpoint': json.loads((DRIVE_ROOT / 'init_checkpoint.json').read_text()),
           'settings': json.loads((DRIVE_ROOT / 'settings.json').read_text()),
           'selection': SELECTION, 'results': RESULTS, 'leakage': LEAKAGE, 'timings_s': TIMINGS,
           'profiling': {'train_probe': prof,
                         'loader': json.loads((PROFILING / 'loader.json').read_text()) if (PROFILING / 'loader.json').exists() else None,
                         'gpu_util_train': _pt.parse_nvidia_smi_csv((PROFILING / 'nvidia_smi_train.csv').read_text())
                         if (PROFILING / 'nvidia_smi_train.csv').exists() else None}}
SUMMARY['timings_s']['total_notebook_s_this_session'] = round(time.perf_counter() - T_START, 1)
(DRIVE_ROOT / 'summary.json').write_text(json.dumps(SUMMARY, indent=1, default=str))

def pct(x):
    return '   -  ' if x is None else f'{100 * x:6.2f}%'
print(f"{'set':<16}{'when':<12}{'exact':>8}{'InChIKey':>10}{'stereo ex':>11}{'stereo-only':>13}  counts")
for name in EVAL_SETS:
    for when in ('before', 'after', 'after_last_step'):
        m = RESULTS[when][name]
        print(f"{name:<16}{when:<12}{pct(m['exact']):>8}{pct(m['inchikey']):>10}"
              f"{pct(m.get('has_stereo_exact')):>11}{pct(m.get('stereo_only_acc')):>13}  {m.get('stereo_only_counts')}")
print('Saved to', DRIVE_ROOT)
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
    "colab": {"name": "finetune_stereo.ipynb", "provenance": [], "gpuType": "A100",
              "machine_shape": "hm"},
    "accelerator": "GPU",
}
out = Path(__file__).resolve().parent.parent / "colab" / "finetune_stereo.ipynb"
nbf.write(nb, out)
print("wrote", out)
