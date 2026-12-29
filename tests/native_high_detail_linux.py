"""Native High Detail Linux provisioning contracts (en-US)."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from installer import install_native_high_detail as hd


@unittest.skipIf(os.name == 'nt', 'Linux provisioning contract')
class NativeHighDetailLinux(unittest.TestCase):
    def test_linux_config_points_at_isolated_gguf_environment(self):
        folder = ROOT / 'runtime/pixal-hd-comfy/linux312-test'
        python = folder / 'venv/bin/python'
        with patch.object(hd, '_linux_hd_environment',
                          return_value=(python, folder / 'cuda',
                                        folder / 'venv/lib/python3.12/site-packages')):
            config = hd._linux_config(ROOT)
        self.assertEqual(config['schema'], 1)
        self.assertEqual(config['package'], '../runtime/native-high-detail/library')
        self.assertEqual(config['models'], '../models/trellis2-gguf/weights')
        self.assertTrue(config['python_paths'][0].endswith('/cuda'))
        self.assertTrue(config['python_paths'][1].endswith('site-packages'))
        self.assertNotIn('CC', config['environment'])
        self.assertNotIn('.cmd', str(config))
        self.assertNotIn('.exe', str(config))

    def test_linux_environment_requires_refiner_first(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temporary:
            empty = Path(temporary)
            (empty / 'installer').mkdir()
            for name in ('requirements-pixal-hd-comfy-linux312.lock.txt',
                         'pixal-hd-comfy-linux.json'):
                (empty / 'installer' / name).write_text('fixture')
            with patch('installer.install_pixal_comfy_linux.hd_runtime',
                       side_effect=ValueError('missing')):
                with self.assertRaises(ValueError) as caught:
                    hd._linux_hd_environment(empty)
        self.assertIn('--with-pixal-comfy-hd', str(caught.exception))

    def test_component_flags_include_native_high_detail(self):
        import component_manager
        for profile in ('high_detail_native', 'high_detail_pixal3d_turnaround',
                        'high_detail_pixal3d_multiview'):
            self.assertIn('--with-native-high-detail',
                          component_manager.LINUX_INSTALL_FLAGS[profile])


if __name__ == '__main__':
    unittest.main()
