"""Model hub preparation, weight recovery, and checkpoint hydration cell generator.

Initializes model manifolds in LemGendaryModels and searches KaggleHub / Google Drive
for prior checkpoints and metrics histories.
"""

from typing import Any

from training.platform_paths import platform_paths

from ..registry import ModelNotebookMeta
from .base import make_code_cell


def build_hub_prep_cell(meta: ModelNotebookMeta, target: str = "kaggle") -> dict[str, Any]:
    """Build the model hub structure initialization code cell."""
    hub_root = platform_paths(target).hub_root
    source = [
        "import os\n",
        "\n",
        f"hub_root = '{hub_root}'\n",
        f"model_key = '{meta.identity.model_key}'\n",
        "model_dir = os.path.join(hub_root, model_key)\n",
        "ckpt_dir = os.path.join(model_dir, 'checkpoints')\n",
        "nb_dir = os.path.join(model_dir, 'notebooks')\n",
        "vis_dir = os.path.join(model_dir, 'visualizations')\n",
        "dist_dir = os.path.join(model_dir, 'dist', 'kaggle')\n",
        "\n",
        "print(f'[HUB] Initializing Canonical Manifold for {model_key}...')\n",
        "os.makedirs(ckpt_dir, exist_ok=True)\n",
        "os.makedirs(nb_dir, exist_ok=True)\n",
        "os.makedirs(vis_dir, exist_ok=True)\n",
        "os.makedirs(os.path.join(dist_dir, 'pytorch'), exist_ok=True)\n",
        "os.makedirs(os.path.join(dist_dir, 'onnx_fp32'), exist_ok=True)\n",
        "os.makedirs(os.path.join(dist_dir, 'onnx_fp16'), exist_ok=True)\n",
        "print(f'[OK] Canonical manifold structure ready at {model_dir}')\n",
    ]
    return make_code_cell(source)


def _suite_import_lines(target: str) -> list[str]:
    """Put the suite checkout on ``sys.path`` and import the one model-file loader.

    Only the interactive loader cell uses this: it loads weights into the notebook process on
    purpose. The training notebook's recovery cell reads epochs in a fresh interpreter.
    """
    return [
        "import glob\n",
        "import os\n",
        "import shutil\n",
        "import sys\n",
        "import torch\n",
        f"suite_path = {platform_paths(target).suite_dir!r}\n",
        "if suite_path not in sys.path:\n",
        "    sys.path.insert(0, suite_path)\n",
        "from training.utils.model_payload import checkpoint_epoch, load_model_payload\n",
    ]


def _recovery_preamble_lines(target: str) -> list[str]:
    """The suite checkout the recovery cell runs its epoch probe in."""
    if target == "kaggle":
        return [
            "import json\n",
            "import os\n",
            "import shutil\n",
            "import subprocess\n",
            "import sys\n",
            "\n",
            "import kagglehub\n",
            "from kagglehub import exceptions as kh_exc\n",
            "\n",
            f"suite_path = {platform_paths(target).suite_dir!r}\n",
        ]
    return [
        "import json\n",
        "import os\n",
        "import shutil\n",
        "import subprocess\n",
        "import sys\n",
        "\n",
        f"suite_path = {platform_paths(target).suite_dir!r}\n",
    ]


def _model_dir_lines(meta: ModelNotebookMeta, target: str) -> list[str]:
    paths = platform_paths(target)
    hub_root = paths.hub_root.replace("\\", "/")
    return [
        "\n",
        f"hub_root = {hub_root!r}\n",
        f"model_key = {meta.identity.model_key!r}\n",
        f"model_slug = {meta.kaggle.slug!r}\n",
        f"model_hub_dir = {hub_root + '/' + meta.identity.model_key!r}\n",
        "ckpt_hub_dir = os.path.join(model_hub_dir, 'checkpoints')\n",
        "os.makedirs(ckpt_hub_dir, exist_ok=True)\n",
    ]


_RECOVERY_HELPERS = [
    "\n",
    "def _target_name(fname):\n",
    "    # latest/last, best, progress, vault_* and *_fold* checkpoints; skip others.\n",
    "    stem, ext = os.path.splitext(fname)\n",
    "    low = stem.lower()\n",
    "    if ext.lower() not in ('.pth', '.pt'):\n",
    "        return None\n",
    "    if low.startswith('vault_') or '_fold' in low:\n",
    "        return fname\n",
    "    for key, name in (('progress', 'progress'), ('best', 'best'), ('latest', 'latest'),\n",
    "                      ('last', 'latest')):\n",
    "        if key in low:\n",
    "            return name + ext.lower()\n",
    "    return None\n",
    "\n",
    "def _model_files(root):\n",
    "    found = []\n",
    "    for dirpath, _, files in os.walk(root):\n",
    "        found += [os.path.join(dirpath, f) for f in files if _target_name(f)]\n",
    "    return sorted(found)\n",
    "\n",
    "def _model_dirs(root, max_depth=7):\n",
    "    # Folders named after the Kaggle slug (hyphenated) or the model key.\n",
    "    names = {model_slug.lower(), model_key.lower()}\n",
    "    hits, queue = [], [(root, 0)]\n",
    "    while queue:\n",
    "        curr, depth = queue.pop(0)\n",
    "        try:\n",
    "            entries = sorted(os.scandir(curr), key=lambda e: e.name)\n",
    "        except OSError as scan_err:\n",
    "            print(f'   -> [SKIP] {curr}: {scan_err}')\n",
    "            continue\n",
    "        for entry in entries:\n",
    "            if not entry.is_dir():\n",
    "                continue\n",
    "            if entry.name.lower() in names:\n",
    "                hits.append(entry.path)\n",
    "            elif depth < max_depth:\n",
    "                queue.append((entry.path, depth + 1))\n",
    "    return hits\n",
    "\n",
    "def _stored_epochs(paths):\n",
    "    # The suite reads the epochs in a fresh interpreter: torch in this kernel process may\n",
    "    # be older than the build the dependency cell installed.\n",
    "    if not paths:\n",
    "        return {}\n",
    "    probe = subprocess.run([sys.executable, '-m', 'training.utils.epoch_probe', *paths],\n",
    "                           cwd=suite_path, check=False, capture_output=True, text=True)\n",
    "    if probe.stderr.strip():\n",
    "        print(probe.stderr.rstrip()[-2000:])\n",
    "    if probe.returncode != 0 or not probe.stdout.strip():\n",
    "        raise RuntimeError(f'[RECOVERY] Epoch probe failed with exit code '\n",
    "                           f'{probe.returncode}')\n",
    "    return json.loads(probe.stdout.strip().splitlines()[-1])\n",
    "\n",
    "candidates = []\n",
    "adopted = {}\n",
    "def _adopt_candidates():\n",
    "    # Keep the checkpoint with the newest stored epoch; never compare file sizes.\n",
    "    names = [_target_name(os.path.basename(src)) for src, _ in candidates]\n",
    "    held = {os.path.join(ckpt_hub_dir, n) for n in names}\n",
    "    probed = {src for src, _ in candidates} | {p for p in held if os.path.exists(p)}\n",
    "    epochs = _stored_epochs(sorted(probed))\n",
    "    for (src, label), name in zip(candidates, names, strict=False):\n",
    "        dst = os.path.join(ckpt_hub_dir, name)\n",
    "        src_epoch = epochs.get(src)\n",
    "        if src_epoch is None:\n",
    "            print(f'   -> [SKIP] {src}: no readable epoch')\n",
    "            continue\n",
    "        dst_epoch = epochs.get(dst) if os.path.exists(dst) else None\n",
    "        if dst_epoch is not None and src_epoch <= dst_epoch:\n",
    "            continue\n",
    "        try:\n",
    "            if os.path.lexists(dst):\n",
    "                os.unlink(dst)\n",
    "            if not os.path.realpath(src).startswith('/kaggle/working/'):\n",
    "                os.symlink(src, dst)\n",
    "            else:\n",
    "                shutil.copy2(src, dst)\n",
    "        except OSError as exc:\n",
    "            if os.path.exists(dst):\n",
    "                os.remove(dst)\n",
    "            print(f'   -> [WARNING] {label}: failed copying {name} ({exc}); skipping')\n",
    "            continue\n",
    "        epochs[dst] = src_epoch\n",
    "        adopted[name] = (src_epoch, os.path.dirname(src))\n",
    "        print(f'   -> [OK] {label}: {os.path.basename(src)} (epoch {src_epoch}) -> {name}')\n",
    "\n",
]

_METRICS_LINES = [
    "\n",
    "shutil.rmtree(os.path.join(model_hub_dir, '.export_staging'), ignore_errors=True)\n",
    "_adopt_candidates()\n",
    "_csv_dirs = []\n",
    "for _, _src in adopted.values():\n",
    "    _csv_dirs.extend([os.path.dirname(_src), _src])\n",
    "for _src, _ in candidates:\n",
    "    _d = os.path.dirname(_src)\n",
    "    _csv_dirs.extend([os.path.dirname(_d), _d])\n",
    "_curr_dst = os.path.join(ckpt_hub_dir, 'curriculum_state.json')\n",
    "if not os.path.isfile(_curr_dst):\n",
    "    for _d in dict.fromkeys(_csv_dirs):\n",
    "        for _cand in (os.path.join(_d, 'curriculum_state.json'),\n",
    "                      os.path.join(_d, 'checkpoints', 'curriculum_state.json')):\n",
    "            if os.path.isfile(_cand):\n",
    "                shutil.copy2(_cand, _curr_dst)\n",
    "                print(f'[RECOVERY] Restored curriculum_state.json from {_cand}')\n",
    "                break\n",
    "        if os.path.isfile(_curr_dst):\n",
    "            break\n",
    "_max_ep = max((v[0] for v in adopted.values()), default=None)\n",
    "for _csv_name in ('metrics.csv', 'history.csv'):\n",
    "    _donors = []\n",
    "    for _d in dict.fromkeys(_csv_dirs):\n",
    "        _cand = os.path.join(_d, _csv_name)\n",
    "        if os.path.isfile(_cand) and _cand not in _donors:\n",
    "            _donors.append(_cand)\n",
    "    if _donors:\n",
    "        _dst_csv = os.path.join(model_hub_dir, _csv_name)\n",
    "        _cmd = [sys.executable, '-m', 'training.telemetry.csv_merge', _dst_csv, *_donors]\n",
    "        if _max_ep is not None:\n",
    "            _cmd += ['--max-epoch', str(_max_ep)]\n",
    "        _m_res = subprocess.run(\n",
    "            _cmd, cwd=suite_path, check=False, capture_output=True, text=True\n",
    "        )\n",
    "        if _m_res.returncode == 0:\n",
    "            print(f'[METRICS] {_csv_name} union-merged from {len(_donors)} source(s)')\n",
    "        else:\n",
    "            _err = _m_res.stderr[-500:]\n",
    "            print(\n",
    "                f'[WARNING] {_csv_name} merge exited {_m_res.returncode}: {_err}'\n",
    "            )\n",
    "if not adopted:\n",
    "    print('   -> [SKIP] No newer checkpoint found; keeping the local hub as it is.')\n",
]


def build_checkpoint_recovery_cell(
    meta: ModelNotebookMeta, target: str = "kaggle"
) -> dict[str, Any]:
    """Build the checkpoint and metrics recovery code cell.

    Kaggle: the latest ``pytorch/default`` Hub version is loaded first (every model file in
    the explicit download folder, no name filter); ``/kaggle/input`` folders named after the
    Kaggle slug or the model key are used only when their checkpoints are newer. Colab: Google
    Drive folders named after the slug or key. Every choice compares the epoch stored in the
    checkpoint (``training.utils.model_payload.checkpoint_epoch``), never the file size, so a
    pinned old ``model_sources`` version cannot replace newer weights. The epochs are read
    by ``training.utils.epoch_probe`` in a fresh interpreter, never by torch in the notebook's
    own kernel process.
    """
    source = [
        *_recovery_preamble_lines(target),
        *_model_dir_lines(meta, target),
        "print(f'[RECOVERY] Looking for {model_key} checkpoints ({model_slug})...')\n",
        *_RECOVERY_HELPERS,
    ]
    if target == "kaggle":
        source += [
            "hub_errors = (OSError, ValueError, kh_exc.BackendError, kh_exc.NotFoundError,\n",
            "              kh_exc.CredentialError, kh_exc.UnauthenticatedError,\n",
            "              kh_exc.DataCorruptionError, kh_exc.KaggleEnvironmentError)\n",
            "_prev_disable = os.environ.get('KAGGLE_DISABLE_CACHE')\n",
            "os.environ['KAGGLE_DISABLE_CACHE'] = 'true'\n",
            "try:\n",
            f"    hub_dir = kagglehub.model_download({meta.kaggle.pytorch_default!r})\n",
            "except hub_errors as kh_err:\n",
            "    hub_dir = None\n",
            "    print(f'   -> [KAGGLEHUB] No Hub version: {kh_err}')\n",
            "finally:\n",
            "    if _prev_disable is None:\n",
            "        os.environ.pop('KAGGLE_DISABLE_CACHE', None)\n",
            "    else:\n",
            "        os.environ['KAGGLE_DISABLE_CACHE'] = _prev_disable\n",
            "if hub_dir and os.path.isdir(hub_dir):\n",
            "    for src in _model_files(hub_dir):\n",
            "        candidates.append((src, 'Hub latest'))\n",
            "if os.path.isdir('/kaggle/input'):\n",
            "    for mount in _model_dirs('/kaggle/input'):\n",
            "        for src in _model_files(mount):\n",
            "            candidates.append((src, 'Input mount (newer)'))\n",
        ]
    else:
        source += [
            "drive_root = '/content/drive/MyDrive'\n",
            "if os.path.isdir(drive_root):\n",
            "    for folder in _model_dirs(drive_root):\n",
            "        for src in _model_files(folder):\n",
            "            candidates.append((src, 'Google Drive'))\n",
        ]
    source += _METRICS_LINES
    return make_code_cell(source)


def build_stealth_cell(meta: ModelNotebookMeta, target: str = "kaggle") -> dict[str, Any]:
    """Build the cell that loads the newest local checkpoint (by stored epoch).

    Every ``.pth`` and ``.pt`` file of the hub ``checkpoints`` folder is considered; the one
    with the highest stored epoch is loaded through the shared model-file loader.
    """
    source = [
        *_suite_import_lines(target),
        *_model_dir_lines(meta, target),
        "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
        "ckpts = [p for ext in ('*.pth', '*.pt')\n",
        "         for p in glob.glob(os.path.join(ckpt_hub_dir, ext))]\n",
        "scored = sorted((e, p) for p in ckpts if (e := checkpoint_epoch(p)) is not None)\n",
        "if scored:\n",
        "    epoch, model_path = scored[-1]\n",
        "    payload = load_model_payload(model_path, map_location=device, trust_pickle=True)\n",
        "    print(f'[SOTA] Loaded {os.path.basename(model_path)} (epoch {epoch}, '\n",
        "          f'{len(payload.state_dict)} tensors) on {device}.')\n",
        "else:\n",
        "    print('[WARNING] No existing weights found. Starting from scratch.')\n",
    ]
    return make_code_cell(source)
