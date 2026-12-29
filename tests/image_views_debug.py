"""Debug logging and generic anti-mirroring wording for reference views."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import image_views as views
from image_views_debug import ViewDebugLog, debug_mode, prompt_fields


class ImageViewsDebugTests(unittest.TestCase):
    def test_debug_log_writes_jsonl_snapshot_and_echo(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            echoed = []
            log = ViewDebugLog(folder, request_id='req-1', mode='on',
                               echo=lambda line, flush=False: echoed.append(line))
            log.event('request_created', mirror=False, seed=12345, steps=35, guidance=5.0,
                      inference_prompt='asymmetric subject')
            log.event('flux_prompt_encoded', **prompt_fields('left', 'exact composed prompt'),
                      token_count=42)
            try:
                raise RuntimeError('boom')
            except RuntimeError as error:
                log.error('job_failed', error)
            lines = (folder / 'debug.jsonl').read_text(encoding='utf-8').splitlines()
            self.assertEqual(len(lines), 3)
            records = [json.loads(line) for line in lines]
            self.assertEqual(records[0]['request_id'], 'req-1')
            self.assertFalse(records[0]['mirror'])
            self.assertEqual(records[1]['prompt'], 'exact composed prompt')
            self.assertEqual(len(records[1]['prompt_sha256']), 64)
            self.assertIn('RuntimeError: boom', records[2]['traceback'])
            snapshot = json.loads((folder / 'debug.json').read_text(encoding='utf-8'))
            self.assertEqual(snapshot['event_count'], 3)
            self.assertTrue(all(line.startswith('[image-views-debug] ') for line in echoed))

    def test_event_accepts_reserved_field_names(self):
        # Regression: generation_finished passes its own elapsed_seconds;
        # the log record also sets elapsed_seconds and dict() raised,
        # discarding the finished views.
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            log = ViewDebugLog(folder, request_id='req-2', mode='on', echo=None)
            record = log.event('generation_finished', elapsed_seconds=12.5,
                               event='spoof', request_id='spoof', timestamp=0,
                               views=[dict(role='left')])
            self.assertEqual(record['event'], 'generation_finished')
            self.assertEqual(record['request_id'], 'req-2')
            self.assertEqual(record['generation_elapsed_seconds'], 12.5)
            self.assertEqual(record['field_event'], 'spoof')
            lines = (folder / 'debug.jsonl').read_text(encoding='utf-8').splitlines()
            self.assertEqual(json.loads(lines[0])['generation_elapsed_seconds'], 12.5)

    def test_debug_mode_env(self):
        self.assertEqual(debug_mode({}), 'on')
        self.assertEqual(debug_mode({'TRELLIS_IMAGE_VIEWS_DEBUG': '0'}), 'off')
        self.assertEqual(debug_mode({'TRELLIS_IMAGE_VIEWS_DEBUG': 'verbose'}), 'verbose')

    def test_anti_mirroring_template_is_generic(self):
        for prompt in views.prompts_for(90, mirror=False).values():
            lowered = prompt.lower()
            self.assertIn('anti-mirroring', lowered)
            self.assertNotIn('battery only on the', lowered)
            self.assertNotIn('esc, receiver and servo on the', lowered)
            self.assertNotIn('battery or tank', lowered)


if __name__ == '__main__':
    unittest.main()
