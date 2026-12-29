"""Linux standalone BiRefNet installer contracts (en-US)."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from installer import install_native_birefnet as setup


@unittest.skipIf(os.name == 'nt', 'Linux installer contract')
class NativeBiRefNetLinux(unittest.TestCase):
    def test_configuration_points_at_wtivo_runtime_and_overlay(self):
        config = setup._configuration()
        self.assertEqual(config['python'], '../.tools/wtivo/runtime/bin/python')
        self.assertEqual(config['weights'], '../models/native-pixal3d')
        self.assertEqual(config['birefnet'],
                         '../runtime/native-pixal3d/packages/birefnet_native')
        self.assertEqual(config['dependencies'],
                         ['../runtime/native-pixal3d/packages/birefnet-deps'])

    def test_weight_entry_is_the_pinned_checkpoint(self):
        entry = setup._weight_entry(setup._manifest())
        self.assertEqual(entry['path'], 'background_removal/birefnet.safetensors')
        self.assertEqual(entry['bytes'], 444473596)

    def test_lock_pins_mask_dependencies_with_hashes(self):
        lock = setup.LOCK.read_text(encoding='utf-8')
        for pin in ('pillow==13.0.0', 'safetensors==0.8.0', 'timm==1.0.22',
                    'transformers==5.24.0', 'torchvision==0.24.1+cu128'):
            self.assertIn(pin, lock)
        self.assertIn('--hash=sha256:', lock)
        self.assertNotIn('\ntorch==', lock)

    def test_failed_smoke_removes_config(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            (root / 'config').mkdir()
            with patch.object(setup, 'install_runtime'), \
                    patch.object(setup, 'fetch_asset'), \
                    patch.object(setup, 'install_packages'), \
                    patch.object(setup, 'runtime_python', return_value=Path('/bin/true')), \
                    patch.object(setup, 'verify', side_effect=RuntimeError('smoke failed')):
                with self.assertRaises(RuntimeError):
                    setup.install(root)
            self.assertFalse((root / setup.CONFIG).exists())

    def test_existing_different_config_is_preserved(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            config = root / setup.CONFIG
            config.parent.mkdir(parents=True)
            config.write_text(json.dumps({'python': '../elsewhere'}))
            with patch.object(setup, 'install_runtime'), \
                    patch.object(setup, 'fetch_asset'), \
                    patch.object(setup, 'install_packages'), \
                    patch.object(setup, 'runtime_python', return_value=Path('/bin/true')):
                with self.assertRaises(ValueError):
                    setup.install(root)
            self.assertEqual(json.loads(config.read_text()), {'python': '../elsewhere'})


if __name__ == '__main__':
    unittest.main()
