"""Install the UltraTex operators and checkpoints used by Studio's native profiles."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from installer.native_workflow_install_common import (digest, fetch_asset, install_packages, safe_path,
                                                      verify_asset, write_json)
from installer.native_workflow_python import RUNTIME_PATH, runtime_python
from studio_model_assets import model_asset_path
from native_ultratex.dependencies import EXTRA, LEGACY, LOCK, dependency_paths, geometry_paths, missing_pins


RUNTIME = Path('runtime/native-game-texture')
MANIFEST = Path(__file__).with_name('native-ultratex-manifest.json')
LEGACY_WITNESS_FILES = frozenset({
    'dependencies.json', 'model-manifest.json', 'native_ultratex_models.py',
    'native_ultratex_recipe.py', 'prepare_character05.py', 'run_character05_texture.py',
    'tokenizer/NOTICE.txt',
})

TOKENIZER_NOTICE = (
    'Qwen2.5-VL-7B-Instruct tokenizer vocabulary and BPE merges, Apache-2.0.\n'
    'Source revision cc594898137f460bfe9f0759e9844b3ce807cfb5, https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct.\n'
    'This workflow variant adds the BPE version header and uses adapted token and template settings.\n'
    'It preserves Qwen3 think token IDs. The Qwen license text is included.\n'
)


RECIPE = Path('runtime/native-game-geometry/character-05-recipe.json')
RECIPE_SHA256 = 'f0a041581429eb673b3decd57183c87b3444e71231041ca23d6ed5829d6cfa9d'


def _install_recipe(root):
    # UltraTex loads the Character 05 recipe at runtime; derive it from the
    # bundled workflow exactly like the game-geometry installer (CRLF form).
    recipe = safe_path(root, RECIPE)
    if recipe.is_file() and digest(recipe) == RECIPE_SHA256:
        return
    source = safe_path(root, 'comfy_workflows/game-asset-character-05.json')
    crlf, lf = bytes([13, 10]), bytes([10])
    data = source.read_bytes().replace(crlf, lf).replace(lf, crlf)
    recipe.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.recipe-', dir=recipe.parent) as work:
        pending = Path(work) / recipe.name
        pending.write_bytes(data)
        if digest(pending) != RECIPE_SHA256:
            raise ValueError('The bundled Character 05 workflow does not match the pinned recipe.')
        pending.replace(recipe)


def manifest():
    return json.loads(MANIFEST.read_text(encoding='utf-8'))


def _verify_license(root, data):
    terms = data['license']
    if digest(safe_path(root, terms['path'])) != terms['sha256']:
        raise ValueError('The bundled FLUX.2 license differs from the accepted version.')


def install_sources(root, data):
    def fetch_source(entry):
        return fetch_asset(root, entry, RUNTIME / entry['path'])

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch_source, data['source_files']))
    notice = safe_path(root, RUNTIME / 'tokenizer/NOTICE.txt')
    if not notice.exists():
        notice.write_text(TOKENIZER_NOTICE, encoding='utf-8')


def _source_receipt(data):
    return {'schema': 1, 'workflow': 'PixelArtistry Character 05 UltraTex', 'sources': data['source_revisions'],
            'files': {entry['path']: entry['sha256'] for entry in data['source_files']}}


def _model_receipt(data):
    return [{key: entry[key] for key in ('path', 'bytes', 'sha256')} for entry in data['models']]


def _read_receipt(root, name):
    path = safe_path(root, RUNTIME / name)
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _matches_source_receipt(root, installed, expected):
    if installed == expected:
        return True
    # Early native installations recorded the CUDA witness and seven extra files.
    if not isinstance(installed, dict) or installed.keys() != expected.keys() | {'gpu_witness'}:
        return False
    if any(installed[key] != expected[key] for key in ('schema', 'workflow', 'sources')):
        return False
    files = installed['files']
    if not isinstance(files, dict) or files.keys() != expected['files'].keys() | LEGACY_WITNESS_FILES:
        return False
    if any(files[name] != expected_hash for name, expected_hash in expected['files'].items()):
        return False
    for name in LEGACY_WITNESS_FILES:
        path = safe_path(root, RUNTIME / name)
        if not path.is_file() or digest(path) != files[name]:
            return False
    return True


def _install_dependencies(root):
    try:
        dependency_paths(root)
        return
    except RuntimeError:
        pass
    python = runtime_python(root)
    shared = geometry_paths(root)
    if shared:
        # Download only the pinned packages the shape component does not supply.
        runtime = safe_path(root, RUNTIME)
        runtime.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.ultratex-lock-', dir=runtime) as temporary:
            lock = Path(temporary) / LOCK.name
            lock.write_text('\n'.join(missing_pins(root, shared)) + '\n', encoding='utf-8')
            install_packages(root, python, EXTRA, lock)
    else:
        install_packages(root, python, LEGACY, root / LOCK)
    dependency_paths(root)


def _probe(root, receipt):
    python = runtime_python(root)
    runtime = safe_path(root, RUNTIME)
    program = '''
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
runtime = Path(sys.argv[2])
sys.path[:0] = [str(root / 'native_ultratex'), str(runtime / 'modules'), str(root)]
import prepare_character05
import gguf, moderngl, scipy.sparse, torch, triton
from transformers import Qwen2Tokenizer, Qwen3Config, Qwen3Model
from utx_graphics import bake, conditions, fastbake, guidance, render
from run_character05_texture import assert_native_imports, load_texture_recipe, selected_sources
from native_ultratex.dependencies import triton_compiler
triton_compiler()
selected_sources(json.loads(sys.argv[3]))
load_texture_recipe()
assert torch.cuda.is_available(), 'UltraTex requires CUDA.'
assert_native_imports()
print('Standalone UltraTex operators, recipe and CUDA verified.')
'''
    subprocess.run([python, '-I', '-B', '-c', program, root, runtime, json.dumps(receipt)], cwd=root, check=True)


def _image_reference_probe(root):
    python = runtime_python(root)
    program = '''
import sys
from pathlib import Path
assert sys.version_info[:2] == (3, 12)
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from image_views_job import bootstrap
bootstrap(root)
import gguf, numpy, psutil
from PIL import Image
from safetensors import safe_open
assert 'torch' not in sys.modules
print('Native reference-image dependencies and supervisor bootstrap verified.')
'''
    subprocess.run([python, '-I', '-B', '-c', program, root], cwd=root, check=True)


def ensure_image_references(root, *, verify_only=False):
    """Prepare only the shared FLUX image editor, keeping full texture receipts intact."""
    from image_clay import MODEL_FILES, SOURCE_FILES, worker_python

    data = manifest()
    _verify_license(root, data)
    worker_python(root)
    source_names = {*SOURCE_FILES, 'sources/LICENSE.GGUF', 'sources/LICENSE.UltraTex', 'tokenizer/LICENSE'}
    sources = [entry for entry in data['source_files'] if entry['path'] in source_names]
    models = [entry for entry in data['models'] if entry['path'] in MODEL_FILES.values()]
    if ({entry['path'] for entry in sources} != source_names
            or {entry['path'] for entry in models} != set(MODEL_FILES.values())):
        raise ValueError('The pinned native reference-image assets are incomplete.')
    if verify_only:
        dependency_paths(root)
        for entry in sources:
            verify_asset(safe_path(root, RUNTIME / entry['path']), entry)
        for entry in models:
            verify_asset(Path(root) / model_asset_path(root, 'native-ultratex', entry['path']), entry)
    else:
        _install_dependencies(root)
        install_sources(root, {**data, 'source_files': sources})
        for entry in models:
            fetch_asset(root, entry, model_asset_path(root, 'native-ultratex', entry['path']))
    _image_reference_probe(root)


def verify(root):
    data = manifest()
    _verify_license(root, data)
    for entry in data['source_files']:
        verify_asset(safe_path(root, RUNTIME / entry['path']), entry)
    for entry in data['models']:
        verify_asset(Path(root) / model_asset_path(root, 'native-ultratex', entry['path']), entry)
    dependency_paths(root)
    models = _read_receipt(root, 'model-manifest.json')
    if models != _model_receipt(data):
        raise ValueError('The installed UltraTex checkpoint manifest does not match the Setup version.')
    sources = _read_receipt(root, 'source-manifest.json')
    if not _matches_source_receipt(root, sources, _source_receipt(data)):
        raise ValueError('The installed UltraTex source manifest does not match the Setup version.')
    _probe(root, sources)


def install(root):
    data = manifest()
    _verify_license(root, data)
    _install_dependencies(root)
    _install_recipe(root)
    install_sources(root, data)
    receipt = _source_receipt(data)
    _probe(root, receipt)
    for entry in data['models']:
        fetch_asset(root, entry, model_asset_path(root, 'native-ultratex', entry['path']))
    models = _model_receipt(data)
    if _read_receipt(root, 'model-manifest.json') != models:
        write_json(root, RUNTIME / 'model-manifest.json', models)
    if not _matches_source_receipt(root, _read_receipt(root, 'source-manifest.json'), receipt):
        write_json(root, RUNTIME / 'source-manifest.json', receipt)


def main():
    """Provision the standalone UltraTex runtime (Linux x86_64 or Windows)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    if os.name != 'nt':
        # FLUX terms must already be accepted on the host; never invent consent.
        import component_install_state
        state = component_install_state.license_state(root, ('flux',))
        if not state['accepted']:
            raise SystemExit('FLUX.2 terms are not recorded as accepted on this host; '
                             'run ./auto-diagnose.sh first.')
    from installer.native_workflow_python import install_runtime
    install_runtime(root)
    if args.verify_only:
        verify(root)
        print('Standalone UltraTex runtime verified.')
    else:
        install(root)
        verify(root)
        print('Standalone UltraTex runtime installed and verified.')


if __name__ == '__main__':
    main()
