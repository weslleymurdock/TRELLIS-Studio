"""Provision the standalone BiRefNet foreground-mask runtime on Linux.

The mask worker (native_pixal3d.py --mask-only) needs the pinned BiRefNet
source, its checkpoint, and a small dependency overlay on top of the shared
native workflow Python (wtivo) runtime. Windows provisions the same pieces
through the native workflows Setup; this installer is the additive Linux
path following the Pixal3D / High Detail / UltraTex pattern: verified
SHA-256 downloads, hash-pinned wheels, config written only after a real
mask smoke check passes.
"""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))

from installer.native_workflow_install_common import (
    fetch_asset, install_packages, safe_path, verify_asset, verify_packages, write_json,
)
from installer.native_workflow_python import RUNTIME_PATH, install_runtime, runtime_python
from studio_model_assets import model_asset_path

HERE = Path(__file__).resolve().parent
CONFIG = Path('config/native-birefnet.json')
SOURCE_DIR = Path('runtime/native-pixal3d/packages/birefnet_native')
DEPS = Path('runtime/native-pixal3d/packages/birefnet-deps')
WEIGHTS = Path('models/native-pixal3d')
LOCK = HERE / 'requirements-native-birefnet-linux312.lock.txt'


def _manifest():
    spec = json.loads((HERE / 'native-game-geometry-manifest.json').read_text(encoding='utf-8'))
    if spec['schema_version'] != 1:
        raise ValueError('Unsupported native Game Asset manifest version.')
    return spec


def _weight_entry(spec):
    for entry in spec['weights']:
        if entry['path'] == 'background_removal/birefnet.safetensors':
            return entry
    raise ValueError('The manifest does not pin the BiRefNet checkpoint.')


def _configuration():
    def relative(path):
        return '../' + Path(path).as_posix()

    return {
        'python': relative(RUNTIME_PATH),
        'weights': relative(WEIGHTS),
        'birefnet': relative(SOURCE_DIR),
        'dependencies': [relative(DEPS)],
    }


def _require_linux():
    if sys.platform != 'linux' or platform.machine() != 'x86_64':
        raise RuntimeError('The standalone BiRefNet Linux installer requires Linux x86_64; '
                           'Windows uses the native workflows Setup.')


def _smoke(root):
    """Run the real CPU mask worker on a synthetic reference."""
    python = runtime_python(root)
    with TemporaryDirectory(prefix='.birefnet-smoke-', dir=safe_path(root, 'temp') if (root / 'temp').is_dir() else root) as work:
        work = Path(work)
        image = work / 'input.png'
        subprocess.run([python, '-I', '-B', '-c',
                        'import sys; sys.path.insert(0, sys.argv[2]); '
                        'from PIL import Image; Image.new("RGB", (64, 64), (200, 30, 30)).save(sys.argv[1])',
                        str(image), str(safe_path(root, DEPS))], cwd=root, check=True, timeout=120)
        output = work / 'foreground.npy'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', HF_HUB_OFFLINE='1',
                   HF_HUB_DISABLE_TELEMETRY='1', TRANSFORMERS_OFFLINE='1')
        subprocess.run([python, '-B', '-u', str(root / 'native_pixal3d.py'), str(image), str(output),
                        '--mask-only'], cwd=work, env=env, check=True, timeout=600)
        subprocess.run([python, '-I', '-B', '-c',
                        'import numpy, sys; mask = numpy.load(sys.argv[1]); '
                        'assert mask.shape == (64, 64) and mask.dtype.name == "float32"; '
                        'assert numpy.isfinite(mask).all() and 0 <= mask.min() and mask.max() <= 1',
                        str(output)], cwd=root, check=True, timeout=120)


def verify(root):
    root = Path(root).resolve(strict=True)
    _require_linux()
    spec = _manifest()
    config = json.loads(safe_path(root, CONFIG).read_text(encoding='utf-8-sig'))
    if config != _configuration():
        raise ValueError('The standalone BiRefNet configuration differs from the Linux installer layout.')
    for entry in (*spec['vision_sources'], spec['birefnet_license']):
        verify_asset(safe_path(root, entry['destination']), entry)
    entry = _weight_entry(spec)
    verify_asset(model_asset_path(root, 'native-pixal3d', entry['path']), entry)
    verify_packages(safe_path(root, DEPS), LOCK)
    from native_pixal3d import texture_mask_status
    status = texture_mask_status()
    if not status['available']:
        raise RuntimeError(status['reason'])
    _smoke(root)
    print('Standalone BiRefNet foreground-mask runtime verified on Linux.', flush=True)
    return status


def install(root):
    root = Path(root).resolve(strict=True)
    _require_linux()
    spec = _manifest()
    install_runtime(root)
    for entry in (*spec['vision_sources'], spec['birefnet_license']):
        fetch_asset(root, entry, entry['destination'])
    entry = _weight_entry(spec)
    fetch_asset(root, entry, model_asset_path(root, 'native-pixal3d', entry['path']))
    install_packages(root, runtime_python(root), DEPS, LOCK, index=(
        '--index-strategy', 'unsafe-best-match',
        '--index-url', 'https://download.pytorch.org/whl/cu128',
        '--extra-index-url', 'https://pypi.org/simple'))
    config = safe_path(root, CONFIG)
    if config.is_file() and json.loads(config.read_text(encoding='utf-8-sig')) != _configuration():
        raise ValueError('An existing BiRefNet configuration differs and was preserved.')
    if not config.is_file():
        write_json(root, CONFIG, _configuration())
    try:
        return verify(root)
    except BaseException:
        # Never leave a config that claims readiness after a failed smoke.
        config.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if root != SOURCE:
        parser.error('Run the copy of this script in the installation being configured.')
    try:
        verify(root) if args.verify_only else install(root)
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'BIREFNET SETUP STOPPED: {error}\n')


if __name__ == '__main__':
    main()
