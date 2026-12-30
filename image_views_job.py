"""Run one immutable reference-view request in the scheduled native worker."""
from pathlib import Path
import math
import os
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from image_views_storage import (ALL_ROLES, KIND, MAX_IMAGE_BYTES, OUTPUTS, REQUEST, RESOLUTION,
                                 ROLES, SOURCE, SUPPLIED, azimuths, discard_outputs, file_hash)
from studio_workspace import read, write
from image_views_debug import ViewDebugLog


def bootstrap(runtime_root=ROOT):
    """Use only the installed pinned native packages, before Pillow/Torch imports."""
    from native_ultratex.dependencies import dependency_paths
    sys.path[1:1] = [str(path) for path in dependency_paths(runtime_root)]


def run(folder):
    from PIL import Image
    import image_views

    folder = Path(folder).resolve()
    request = read(folder / REQUEST)
    settings = read(folder / 'settings.json')
    if settings.get('source_kind') != KIND:
        raise ValueError('Unknown image operation.')
    source = folder / SOURCE
    supplied_roles = [role for role in ALL_ROLES if role in (request.get('supplied_roles') or ['front'])]
    missing_roles = [role for role in ALL_ROLES if role not in supplied_roles]
    supplied_paths = {role: folder / SUPPLIED[role] for role in supplied_roles}
    if 'front' in supplied_roles and not supplied_paths['front'].exists():
        supplied_paths['front'] = source
    started = time.monotonic()
    debug = ViewDebugLog(folder, request_id=folder.name)
    debug.event('job_started', operation=KIND, profile=request.get('profile'), side_angle=request.get('side_angle'),
                mirror=request.get('mirror', False), seed=request.get('seed'), steps=request.get('steps'),
                guidance=request.get('guidance'), inference_prompt=request.get('inference_prompt', ''),
                negative_prompt=request.get('negative_prompt', ''), supplied_roles=supplied_roles,
                missing_roles=missing_roles, generated_roles=missing_roles,
                supplied_sha256=request.get('supplied_sha256', {}), source_sha256=request.get('source_sha256'),
                source_path=str(source), debug_mode=debug.mode)

    def cancelled():
        return (folder / 'cancel-requested.json').exists()

    def validate_source():
        expected = request.get('supplied_sha256') or {}
        if (not supplied_roles or not missing_roles
                or request.get('side_angle') != settings.get('side_angle')
                or request.get('side_angle') not in (40, 90)
                or source.is_symlink() or source.resolve() != source or not source.is_file()
                or file_hash(source) != request['source_sha256']):
            raise ValueError('The supplied reference images or view angle changed. Generate views from the current images.')
        for role, path in supplied_paths.items():
            if (path.is_symlink() or path.resolve() != path or not path.is_file()
                    or expected.get(role) and file_hash(path) != expected[role]):
                raise ValueError('A supplied reference image changed. Generate views from the current images.')

    def progress(message, percentage):
        if cancelled():
            raise InterruptedError('View generation cancelled.')
        percentage = float(percentage)
        if not math.isfinite(percentage):
            percentage = 0
        write(folder / 'status.json', dict(state='running', stage=str(message)[:240],
              progress=min(99, max(0, percentage)), operation=KIND))
        print(str(message)[:240], flush=True)

    try:
        validate_source()
        if cancelled():
            raise InterruptedError('View generation cancelled.')
        progress('Preparing the reference views', 1)
        from gpu_runtime import configure_interactive_process, select_gpu
        configure_interactive_process()
        select_gpu(ROOT)
        report = image_views.generate_views(
                    supplied_paths, folder, runtime_root=ROOT, seed=request['seed'],
                    side_angle=request['side_angle'],
                    user_prompt=request.get('inference_prompt', ''),
                    negative_prompt=request.get('negative_prompt', ''),
                    steps=request.get('steps', image_views.STEPS),
                    guidance=request.get('guidance', image_views.GUIDANCE),
                    mirror=request.get('mirror', False),
                    progress=progress, cancelled=cancelled, debug=debug)
        validate_source()
        if cancelled():
            raise InterruptedError('View generation cancelled.')
        if not isinstance(report, dict):
            raise ValueError('View generation did not return a valid result.')
        records = report.get('views')
        if (report.get('source_sha256') != request['source_sha256']
                or report.get('side_angle') != request['side_angle']
                or not isinstance(records, list) or len(records) != len(missing_roles)):
            raise ValueError('View generation did not return a complete matching result.')
        if any(not isinstance(item, dict) or not isinstance(item.get('role'), str) for item in records):
            raise ValueError('View generation returned invalid reference roles.')
        by_role = {item['role']: item for item in records}
        if set(by_role) != set(missing_roles):
            raise ValueError('View generation returned invalid reference roles.')
        angles = azimuths(request['side_angle'])
        for role in missing_roles:
            output, item = folder / OUTPUTS[role], by_role[role]
            if (item.get('filename') != OUTPUTS[role] or item.get('azimuth') != angles[role]
                    or item.get('width') != RESOLUTION or item.get('height') != RESOLUTION
                    or output.is_symlink() or output.resolve() != output or not output.is_file()):
                raise ValueError('View generation produced an invalid reference image.')
            if not 0 < output.stat().st_size <= MAX_IMAGE_BYTES:
                raise ValueError('A generated view exceeds the 25 MB reference limit.')
            if file_hash(output) != item.get('sha256'):
                raise ValueError('A generated reference image changed before publication.')
            with Image.open(output) as image:
                if image.format != 'PNG' or image.size != (RESOLUTION, RESOLUTION):
                    raise ValueError('A generated view has unexpected dimensions.')
                image.verify()
        validate_source()
        if cancelled():
            raise InterruptedError('View generation cancelled.')
        result = dict(report, source_sha256=request['source_sha256'], source_token=settings['source_token'],
                      side_angle=request['side_angle'], supplied_roles=supplied_roles,
                      missing_roles=missing_roles, generated_roles=missing_roles,
                      views=[by_role[role] for role in missing_roles],
                      operation_seconds=round(time.monotonic() - started, 3))
        debug.event('job_finished', operation_seconds=result['operation_seconds'], views=result['views'],
                    prompts=result.get('prompts'), negative_prompt=result.get('negative_prompt'),
                    mirror=result.get('mirror'), seed=result.get('seed'), steps=result.get('steps'),
                    guidance=result.get('guidance'), model_sha256=result.get('model_sha256'))
        write(folder / 'result.json', result)
        write(folder / 'status.json', dict(state='done', stage='Reference views ready to review', progress=100, operation=KIND))
        return result
    except InterruptedError as error:
        debug.error('job_cancelled', error)
        discard_outputs(folder)
        write(folder / 'status.json', dict(state='cancelled', stage='View generation cancelled', progress=0, operation=KIND))
    except Exception as error:
        debug.error('job_failed', error)
        traceback.print_exc()
        discard_outputs(folder)
        write(folder / 'status.json', dict(state='error', stage='View generation stopped', progress=0,
                                         error=str(error)[:1000], operation=KIND))
        raise


def supervise(folder):
    """Bound only this request's GPU child; keep the supervisor CPU-only."""
    from native_process import owned_process

    folder = Path(folder).resolve()
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', TRELLIS_INTERACTIVE_COMPUTE='1')
    cancelled_at = None
    debug = ViewDebugLog(folder, request_id=folder.name)
    debug.event('supervisor_started', operation=KIND, debug_mode=debug.mode)
    command = [sys.executable, '-I', '-B', str(Path(__file__).resolve()), '--engine', str(folder)]
    try:
        # The isolated supervisor needs pinned psutil to configure/attach its
        # Windows Job before the GPU child can bootstrap its own packages.
        bootstrap()
        with owned_process(command, memory_limit_bytes=12 * 1024**3 if os.name == 'nt' else None,
                           cores=4 if os.name == 'nt' else None, below_normal=os.name == 'nt',
                           cwd=ROOT, env=environment) as owner:
            while owner.process.poll() is None:
                if (folder / 'cancel-requested.json').exists():
                    if cancelled_at is None:
                        cancelled_at = time.monotonic()
                    elif time.monotonic() - cancelled_at >= 3:
                        owner.stop()
                        break
                time.sleep(.2)
            code = owner.process.wait(timeout=20)
            debug.event('worker_exited', exit_code=code)
    except Exception as error:
        debug.error('supervisor_failed', error)
        traceback.print_exc()
        discard_outputs(folder)
        if (folder / 'cancel-requested.json').exists():
            write(folder / 'status.json', dict(state='cancelled', stage='View generation cancelled', progress=0, operation=KIND))
            return 0
        write(folder / 'status.json', dict(state='error', stage='View generation stopped', progress=0,
              error='The native calculation could not start or complete. Generate the views again.', operation=KIND))
        return 1
    if (folder / 'cancel-requested.json').exists():
        discard_outputs(folder)
        write(folder / 'status.json', dict(state='cancelled', stage='View generation cancelled', progress=0, operation=KIND))
        return 0
    current = read(folder / 'status.json', {})
    if code != 0 or current.get('state') != 'done':
        discard_outputs(folder)
        if current.get('state') != 'error':
            write(folder / 'status.json', dict(state='error', stage='View generation stopped', progress=0,
                error='The native calculation stopped. Generate the views again.', operation=KIND))
        return code or 1
    return 0


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--engine':
        bootstrap()
        run(Path(sys.argv[2]))
    elif len(sys.argv) == 2:
        raise SystemExit(supervise(Path(sys.argv[1])))
    else:
        raise SystemExit('Choose one reference-view operation folder.')
