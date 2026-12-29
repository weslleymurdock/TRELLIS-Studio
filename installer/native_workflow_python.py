"""Provision the isolated Python used by WTiVo, native shape and UltraTex."""

import os
from pathlib import Path
import subprocess
import sys

from installer.native_workflow_install_common import safe_path, verify_packages


WINDOWS = os.name == 'nt'
PYTHON_VERSION = '3.12.15' if WINDOWS else '3.12.12'
TORCH_VERSION = '2.8.0+cu128' if WINDOWS else '2.9.1+cu128'
RUNTIME_PATH = ('.tools/wtivo/runtime/Scripts/python.exe' if WINDOWS
                else '.tools/wtivo/runtime/bin/python')
MANAGED_PATH = '.tools/wtivo/python'
LOCK_NAME = ('requirements-native-workflow-python.txt' if WINDOWS
             else 'requirements-native-workflow-python-linux312.lock.txt')


def runtime_python(root):
    # A Linux venv launcher is a symlink to the base interpreter by design;
    # validate the containing directories, then allow the final link.
    path = Path(RUNTIME_PATH)
    return safe_path(root, path.parent) / path.name


def verify_runtime(root):
    python = runtime_python(root)
    subprocess.run([python, '-I', '-B', '-c',
                    'import pydoc, sys, torch, scipy.sparse, trimesh; from pathlib import Path; '
                    'assert sys.version_info[:2] == (3, 12); '
                    'assert Path(sys.base_prefix).resolve().is_relative_to(Path(sys.argv[1]).resolve()); '
                    'assert Path(pydoc.__file__).resolve().is_relative_to(Path(sys.base_prefix).resolve()); '
                    f'assert torch.__version__ == "{TORCH_VERSION}"; '
                    'assert torch.cuda.is_available(), "CUDA is unavailable for the native workflows"; '
                    'assert torch.ones(1, device="cuda").item() == 1',
                    safe_path(root, MANAGED_PATH) if WINDOWS else (Path(root)/'.tools/python').resolve()], cwd=root, check=True)
    return python


def install_runtime(root):
    root = Path(root).resolve()
    python = runtime_python(root)
    uv = safe_path(root, '.tools/uv/uv.exe' if WINDOWS else '.tools/uv/uv')
    managed = safe_path(root, MANAGED_PATH)
    venv = python.parent.parent
    if python.is_file():
        # Accept an existing installation with a healthy, self-contained base.
        try:
            return verify_runtime(root)
        except subprocess.CalledProcessError:
            pass
    if WINDOWS:
        portable = managed / f'cpython-{PYTHON_VERSION}-windows-x86_64-none/python.exe'
        install_dir = managed
    else:
        # Reuse the managed CPython already provisioned for the Linux refiner.
        # Managed CPython may be a read-only symlink to a shared host install;
        # resolve it without safe_path, and never install into a symlinked dir.
        install_dir = (root / '.tools/python').resolve()
        portable = install_dir / f'cpython-{PYTHON_VERSION}-linux-x86_64-gnu/bin/python3.12'
    if not portable.is_file():
        if (root / '.tools/python').is_symlink():
            raise RuntimeError('Managed CPython is a read-only symlink and the pinned version is missing; provision it in the fork first.')
        subprocess.run([uv, 'python', 'install', PYTHON_VERSION, '--install-dir', install_dir,
                        '--no-bin', '--no-registry', '--no-config'], cwd=root, check=True)
    site = safe_path(root, venv / ('Lib/site-packages' if WINDOWS
                                   else 'lib/python3.12/site-packages'))
    # The stock launcher reads pyvenv.cfg. It keeps the base under this install
    # directory even if a temporary Python used during development was removed.
    subprocess.run([portable, '-I', '-B', '-m', 'venv', '--without-pip', venv], cwd=root, check=True)
    lock = Path(__file__).with_name(LOCK_NAME)
    try:
        verify_packages(site, lock)
    except ValueError:
        index = [] if WINDOWS else ['--index-strategy', 'unsafe-best-match',
                                    '--index-url', 'https://download.pytorch.org/whl/cu128',
                                    '--extra-index-url', 'https://pypi.org/simple']
        subprocess.run([uv, 'pip', 'install', '--no-config', '--no-cache', '--link-mode', 'copy',
                        '--python', python, '--no-deps', '--only-binary', ':all:', '--require-hashes',
                        *index, '-r', lock], cwd=root, check=True)
    verify_packages(site, lock)
    return verify_runtime(root)
