"""Linux component installation and Pixal3D hint contracts (en-US)."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import component_manager
from component_manager import ComponentError, launch_linux
import pixal3d_runtime


@unittest.skipIf(os.name == 'nt', 'Linux launcher contract')
class LinuxInstall(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix='trellis-linux-install-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / 'install-studio.sh').write_text('# fixture\n')

    def launch(self, component):
        with patch('component_manager.subprocess.Popen') as spawn:
            launch_linux(self.root, component)
        return spawn.call_args

    def test_pixal_profile_maps_to_native_installer_without_license_acceptance(self):
        args, kwargs = self.launch('high_detail_pixal3d_turnaround')
        command = args[0]
        self.assertEqual(command[:3], ['bash', str(self.root / 'install-studio.sh'), '--no-launch'])
        self.assertIn('--with-pixal-native', command)
        self.assertIn('--with-pixal-comfy-hd', command)
        self.assertNotIn('--accept-hi3d-licenses', command)
        self.assertNotIn('--accept-dinov3-license', command)
        self.assertNotIn('shell', kwargs)

    def test_recorded_dinov3_acceptance_is_forwarded_not_invented(self):
        config = self.root / 'config'; config.mkdir()
        (config / 'component-install.json').write_text(json.dumps(
            {'schema': 1, 'licenses': {'dinov3': '2026-12-29T00:00:00Z'}}))
        command = self.launch('high_detail_pixal3d_turnaround').args[0]
        self.assertIn('--accept-dinov3-license', command)
        self.assertNotIn('--accept-hi3d-licenses', command)

    def test_recorded_host_license_acceptance_is_forwarded_not_invented(self):
        config = self.root / 'config'; config.mkdir()
        (config / 'component-install.json').write_text(json.dumps(
            {'schema': 1, 'licenses': {'hi3d': '2026-12-29T00:00:00Z'}}))
        command = self.launch('hi3d_comfy_1536').args[0]
        self.assertIn('--accept-hi3d-licenses', command)

    def test_ultratex_maps_to_native_installer_on_linux(self):
        command = self.launch('ultratex').args[0]
        self.assertIn('--with-native-ultratex', command)

    def test_windows_only_component_fails_closed_on_linux(self):
        with self.assertRaises(ComponentError) as caught:
            launch_linux(self.root, 'kimodo')
        self.assertEqual(caught.exception.status, 409)
        self.assertIn('not provisionable on Linux', str(caught.exception))

    def test_linux_hints_never_name_windows_launchers(self):
        for kind in ('multiview', 'single', 'face'):
            hint = pixal3d_runtime.setup_hint(kind)
            self.assertNotIn('.cmd', hint)
        self.assertIn('auto-diagnose.sh', pixal3d_runtime.setup_hint('multiview'))
        self.assertIn('--with-pixal-native', pixal3d_runtime.setup_hint('multiview'))
        self.assertIn('--single-image', pixal3d_runtime.setup_hint('single'))


if __name__ == '__main__':
    unittest.main()
