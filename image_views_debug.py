"""Structured debug logging for reference-view (four-view) generation.

Every request gets an append-only ``debug.jsonl`` event stream plus a
``debug.json`` snapshot inside its private operation folder, and each event
is echoed to the server log as one JSON line prefixed with
``[image-views-debug]``. Events record the exact composed prompts sent to
the FLUX text encoder, sampling parameters, conditioning/output hashes and
dimensions, per-view timings and error tracebacks, so a mirrored or
duplicated side can be traced to prompt, wiring or model behaviour.

No secrets are logged: prompts are user-supplied generation instructions,
images are referenced by SHA-256 only, and tokens/credentials never enter
the payload. Set ``TRELLIS_IMAGE_VIEWS_DEBUG=0`` to disable file logging;
``TRELLIS_IMAGE_VIEWS_DEBUG=verbose`` adds per-step sampler events.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import threading
import time
import traceback

ENV_VAR = 'TRELLIS_IMAGE_VIEWS_DEBUG'
PREFIX = '[image-views-debug]'
DEBUG_JSONL = 'debug.jsonl'
DEBUG_JSON = 'debug.json'


def debug_mode(environ=None):
    """Return 'off', 'on' (default) or 'verbose' from the environment."""
    value = str((environ or os.environ).get(ENV_VAR, 'on')).strip().lower()
    if value in ('0', 'off', 'false', 'no'):
        return 'off'
    if value in ('verbose', '2', 'trace'):
        return 'verbose'
    return 'on'


def text_sha256(text):
    return hashlib.sha256(str(text).encode('utf-8')).hexdigest()


def _jsonable(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return repr(value)


class ViewDebugLog:
    """Append structured events for one image-views request folder."""

    def __init__(self, folder, request_id=None, mode=None, echo=print):
        self.folder = Path(folder) if folder else None
        self.request_id = request_id or (self.folder.name if self.folder else 'unknown')
        self.mode = mode or debug_mode()
        self.echo = echo
        self.events = []
        self._lock = threading.Lock()
        self._started = time.time()

    @property
    def enabled(self):
        return self.mode != 'off'

    @property
    def verbose(self):
        return self.mode == 'verbose'

    def event(self, name, **fields):
        """Record one event; never raise into the generation path."""
        # Caller fields may reuse reserved names (for example the
        # generation elapsed time); rename collisions instead of letting
        # dict() raise into the generation path.
        reserved = {'event', 'request_id', 'timestamp', 'elapsed_seconds'}
        extra = {}
        for key, value in fields.items():
            if key == 'elapsed_seconds':
                key = 'generation_elapsed_seconds'
            elif key in reserved:
                key = 'field_' + key
            extra[key] = _jsonable(value)
        record = dict(event=name, request_id=self.request_id,
                      timestamp=round(time.time(), 3),
                      elapsed_seconds=round(time.time() - self._started, 3),
                      **extra)
        if not self.enabled:
            return record
        try:
            with self._lock:
                self.events.append(record)
                line = json.dumps(record, ensure_ascii=False, sort_keys=True)
                if self.echo is not None:
                    self.echo(f'{PREFIX} {line}', flush=True)
                if self.folder is not None and self.folder.is_dir() and not self.folder.is_symlink():
                    with (self.folder / DEBUG_JSONL).open('a', encoding='utf-8') as stream:
                        stream.write(line + '\n')
                    snapshot = dict(request_id=self.request_id, mode=self.mode,
                                    event_count=len(self.events), events=self.events)
                    temporary = self.folder / (DEBUG_JSON + '.tmp')
                    temporary.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2,
                                                    sort_keys=True), encoding='utf-8')
                    temporary.replace(self.folder / DEBUG_JSON)
        except Exception:
            # Debug logging must never break generation.
            pass
        return record

    def error(self, name, error, **fields):
        return self.event(name, error_type=type(error).__name__, error=str(error)[:2000],
                          traceback=''.join(traceback.format_exception(error))[-8000:], **fields)


def prompt_fields(role, prompt):
    """Exact prompt text plus its hash/length for wiring verification."""
    return dict(role=role, prompt=prompt, prompt_sha256=text_sha256(prompt),
                prompt_chars=len(prompt))
