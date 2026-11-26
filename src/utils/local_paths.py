"""Per-machine dataset paths and GPU settings.

The YAML configs carry the dataset path of the machine where they were written
(``D:\\DOCTORADO\\DATASETS\\...``). Rather than editing every tracked YAML on each
machine, an optional, gitignored ``config/local_paths.yaml`` maps corpus -> path:

    datasets:
      iemocap: "F:\\DOCTORADO\\DATASETS\\EMOTION\\IEMOCAP\\archive\\IEMOCAP_full_release"

``apply_local_paths(config)`` replaces ``config['dataset']['data_path']`` when the
config's corpus has an entry. It runs at config load time, so the ``config.json``
written into each run directory records the path that was actually read.

Without the file nothing changes. An entry pointing to a directory that does not
exist raises instead of silently falling back to the YAML path.

An optional ``gpu`` section adapts the run to the local card without changing the
experiment:

    gpu:
      batch_size: 16   # physical batch; the EFFECTIVE batch of the YAML is kept
      tf32: true       # TF32 matmuls/convs (Ampere and newer)

``batch_size`` rewrites ``training.batch_size`` and ``gradient_accumulation_steps``
so that their product (the effective batch, i.e. samples per optimizer step) stays
the one in the YAML; it uses the largest divisor of the effective batch that does
not exceed the requested size. ``evaluation.batch_size`` follows. ``tf32`` sets
``compute.allow_tf32``, which the training loops apply to ``torch.backends``.
``mixed_precision`` (e.g. ``bf16``) overrides ``training.mixed_precision``; it does
change the numerics, so it is off unless written explicitly.
"""

from pathlib import Path
from typing import Dict, Optional

import yaml

LOCAL_PATHS_FILE = Path(__file__).resolve().parents[2] / 'config' / 'local_paths.yaml'
DEFAULT_CORPUS = 'iemocap'

_cache: Optional[Dict[str, str]] = None
_gpu_cache: Optional[Dict] = None
_announced = set()


def _read_file() -> Dict:
    if not LOCAL_PATHS_FILE.is_file():
        return {}
    with open(LOCAL_PATHS_FILE, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def _load_local_paths() -> Dict[str, str]:
    global _cache
    if _cache is None:
        _cache = {}
        for corpus, path in (_read_file().get('datasets') or {}).items():
            if path:
                _cache[str(corpus).strip().lower()] = str(path)
    return _cache


def _load_local_gpu() -> Dict:
    global _gpu_cache
    if _gpu_cache is None:
        _gpu_cache = dict(_read_file().get('gpu') or {})
    return _gpu_cache


def _largest_divisor_at_most(n: int, limit: int) -> int:
    return max(d for d in range(1, min(n, limit) + 1) if n % d == 0)


def apply_local_gpu(config: Dict) -> Dict:
    """Apply the ``gpu`` section of config/local_paths.yaml, in place. Returns config."""
    gpu = _load_local_gpu()
    training = config.get('training')
    if not gpu or not isinstance(training, dict):
        return config
    cambios = []
    pedido = gpu.get('batch_size')
    if pedido and 'batch_size' in training:
        bs = int(training['batch_size'])
        acc = max(1, int(training.get('gradient_accumulation_steps', 1) or 1))
        efectivo = bs * acc
        nuevo = _largest_divisor_at_most(efectivo, int(pedido))
        if nuevo != bs:
            training['batch_size'] = nuevo
            training['gradient_accumulation_steps'] = efectivo // nuevo
            if isinstance(config.get('evaluation'), dict):
                config['evaluation']['batch_size'] = nuevo
            cambios.append(f"batch {bs}x{acc} -> {nuevo}x{efectivo // nuevo} "
                           f"(efectivo {efectivo})")
    if 'tf32' in gpu:
        config.setdefault('compute', {})['allow_tf32'] = bool(gpu['tf32'])
        cambios.append(f"tf32={bool(gpu['tf32'])}")
    if 'mixed_precision' in gpu:
        training['mixed_precision'] = gpu['mixed_precision']
        cambios.append(f"mixed_precision={gpu['mixed_precision']}")
    if cambios and 'gpu' not in _announced:
        _announced.add('gpu')
        print(f"[local_paths] gpu: {', '.join(cambios)}")
    return config


def apply_tf32(config: Dict) -> None:
    """Apply compute.allow_tf32 (if present) to torch.backends."""
    flag = (config.get('compute') or {}).get('allow_tf32')
    if flag is None:
        return
    import torch
    torch.backends.cuda.matmul.allow_tf32 = bool(flag)
    torch.backends.cudnn.allow_tf32 = bool(flag)


def apply_local_paths(config: Dict) -> Dict:
    """Apply config/local_paths.yaml (dataset path and gpu section), in place. Returns config."""
    apply_local_gpu(config)
    dataset = config.get('dataset')
    if not isinstance(dataset, dict):
        return config
    corpus = (dataset.get('corpus') or DEFAULT_CORPUS).strip().lower()
    local = _load_local_paths().get(corpus)
    if local is None:
        return config
    if not Path(local).is_dir():
        raise FileNotFoundError(
            f"{LOCAL_PATHS_FILE.name}: la ruta de '{corpus}' no existe: {local}"
        )
    previous = dataset.get('data_path')
    dataset['data_path'] = local
    if previous != local and corpus not in _announced:
        _announced.add(corpus)
        print(f"[local_paths] {corpus}: data_path -> {local} (config: {previous})")
    return config
