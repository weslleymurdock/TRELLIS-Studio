"""Temporary reference-view generation on Studio's existing private compute queue."""
import asyncio
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
import uuid

from fastapi import File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from image_clay_api import SHA256, TOKEN, TERMINAL, receive_image
from image_views_storage import (ALL_ROLES, DIRECTORY, KIND, MAX_IMAGE_BYTES, OUTPUTS, REQUEST,
                                 RESOLUTION, ROLES, SCRIPT, SOURCE, SUPPLIED, TTL, azimuths,
                                 discard_outputs, file_hash)
from studio_workspace import ID, read, write
from image_views_debug import ViewDebugLog


def prune(g, now):
    """Expire owned temporary views without interrupting computation/publication."""
    studio = g['STUDIO']
    root = studio.workspace.root.resolve() / DIRECTORY
    if not root.is_dir() or root.resolve() != root:
        return
    for folder in root.iterdir():
        if not ID.fullmatch(folder.name) or not folder.is_dir() or folder.resolve() != folder:
            continue
        info = read(folder / 'settings.json', {})
        if info.get('source_kind') != KIND or info.get('expires_at', now + TTL) > now:
            continue
        pending = g.get('WORKSPACE_CONFIG', {}).get('publication_pending')
        if g['active_job'](folder.name) or pending and pending(folder.name):
            continue
        studio.cancel_pending(folder.name, folder)
        handle = g.get('LOG_HANDLE')
        if handle and Path(handle.name) == folder / 'generation.log':
            handle.close()
            g['LOG_HANDLE'] = None
        try:
            shutil.rmtree(folder)
        except PermissionError:
            pass


def supplied_roles(info):
    roles = info.get('supplied_roles') or ['front']
    return [role for role in ALL_ROLES if role in roles]


def missing_roles(info):
    supplied = supplied_roles(info)
    return [role for role in ALL_ROLES if role not in supplied]


def result_views(folder, info):
    """Accept only the exact generated-role result contract for this request."""
    report = read(folder / 'result.json', {})
    if not isinstance(report, dict):
        return None
    records = report.get('views')
    missing = missing_roles(info)
    if (report.get('source_sha256') != info['source_sha256']
            or report.get('source_token') != info['source_token']
            or report.get('side_angle') != info['side_angle']
            or not isinstance(records, list) or len(records) != len(missing)):
        return None
    if any(not isinstance(item, dict) or not isinstance(item.get('role'), str) for item in records):
        return None
    by_role = {item['role']: item for item in records}
    if set(by_role) != set(missing):
        return None
    angles = azimuths(info['side_angle'])
    for role, record in by_role.items():
        if (record.get('filename') != OUTPUTS[role] or record.get('azimuth') != angles[role]
                or record.get('width') != RESOLUTION or record.get('height') != RESOLUTION
                or not isinstance(record.get('sha256'), str) or not SHA256.fullmatch(record['sha256'])):
            return None
    return [by_role[role] for role in missing]

def install(app, g):
    import image_views as engine

    studio = g['STUDIO']
    root = studio.workspace.root.resolve() / DIRECTORY

    def credit_cost():
        return int(g.get('WORKSPACE_CONFIG', {}).get('compute_credit_cost', 1)) if g.get('WORKSPACE_CONFIG') else 0

    def checked_root():
        if root.resolve() != root:
            raise HTTPException(403, 'Invalid image operation directory.')
        root.mkdir(parents=True, exist_ok=True)

    def lookup(identifier):
        if not ID.fullmatch(identifier):
            raise HTTPException(404)
        folder = root / identifier
        if root.resolve() != root or folder.resolve() != folder or not folder.is_dir():
            raise HTTPException(404, 'Generated views are no longer available.')
        info = read(folder / 'settings.json', {})
        if info.get('source_kind') != KIND:
            raise HTTPException(404)
        if info.get('expires_at', 0) <= time.time():
            raise HTTPException(410, 'These temporary views have expired. Generate them again.')
        return folder, info

    def state(folder, info):
        data = read(folder / 'status.json', {})
        pending = g.get('WORKSPACE_CONFIG', {}).get('publication_pending')
        publishing = g['active_job'](folder.name) or pending and pending(folder.name)
        if data.get('state') == 'done' and publishing:
            data = dict(state='running', stage='Finishing reference views', progress=99)
        elif data.get('state') == 'running' and not publishing:
            data = dict(state='error', stage='View generation interrupted', progress=0,
                        error='The calculation stopped. Generate the views again.')
        elif data.get('state') == 'done' and result_views(folder, info) is None:
            data = dict(state='error', stage='Generated views are incomplete', progress=0,
                        error='The saved result changed or is incomplete. Generate the views again.')
        result = dict(data, id=folder.name, source_sha256=info['source_sha256'], source_token=info['source_token'],
                      side_angle=info['side_angle'], created=info['created'], expires_at=info['expires_at'],
                      inference_prompt=info.get('inference_prompt', ''),
                      negative_prompt=info.get('negative_prompt', ''),
                      steps=info.get('steps', engine.STEPS), guidance=info.get('guidance', engine.GUIDANCE),
                      mirror=info.get('mirror', False), supplied_roles=supplied_roles(info),
                      missing_roles=missing_roles(info), generated_roles=missing_roles(info),
                      supplied_sha256=info.get('supplied_sha256', {}), debug_log='debug.jsonl', debug_snapshot='debug.json',
                      credit_cost=info['credit_cost'])
        if result.get('state') == 'done':
            result['views'] = [dict(role=item['role'], origin='generated', azimuth=item['azimuth'],
                image_url=f'/api/image-views/{folder.name}/image/{item["role"]}?source_sha256={info["source_sha256"]}',
                output_sha256=item['sha256'], width=item['width'], height=item['height'])
                for item in result_views(folder, info)]
        return result

    @app.get('/api/image-views/options')
    async def options():
        cap = await asyncio.to_thread(engine.availability, g['ROOT'])
        busy = bool(g.get('TERRAIN_ACTIVE') or g.get('PROCESS') is not None and g['PROCESS'].poll() is None)
        return dict(cap, ready=bool(cap.get('available')), message=cap.get('reason', ''),
                    credit_cost=credit_cost(), busy=busy,
                    queued=sum(not item.get('cancelled') and read(studio.job_folder(item['id']) / 'status.json', {}).get('state') == 'queued'
                               for item in studio.workspace.ordered()),
                    paused=bool(studio.workspace.queue.get('paused')), retention_seconds=TTL)

    @app.post('/api/image-views', status_code=202)
    async def create(image: UploadFile = File(None),
                     front_image: UploadFile = File(None), left_image: UploadFile = File(None),
                     back_image: UploadFile = File(None), right_image: UploadFile = File(None),
                     source_sha256: str = Form(''), source_token: str = Form(...),
                     supplied_roles: str = Form(''), front_sha256: str = Form(''),
                     left_sha256: str = Form(''), back_sha256: str = Form(''),
                     right_sha256: str = Form(''), side_angle: int = Form(90),
                     inference_prompt: str = Form(''), negative_prompt: str = Form(''),
                     steps: int = Form(25), guidance: float = Form(4.0),
                     mirror: bool = Form(False)):
        uploads = {'front': front_image or image, 'left': left_image,
                   'back': back_image, 'right': right_image}
        hashes = {'front': front_sha256 or source_sha256, 'left': left_sha256,
                  'back': back_sha256, 'right': right_sha256}
        try:
            if not TOKEN.fullmatch(source_token):
                raise HTTPException(400, 'Refresh the reference images before generating views.')
            if side_angle not in (40, 90):
                raise HTTPException(400, 'Choose side views at 40 or 90 degrees.')
            declared = [role.strip() for role in supplied_roles.split(',') if role.strip()]
            supplied = declared or [role for role in ALL_ROLES if uploads[role] is not None]
            if (not supplied or len(set(supplied)) != len(supplied)
                    or any(role not in ALL_ROLES or uploads[role] is None for role in supplied)):
                raise HTTPException(400, 'Supply one or more reference views: front, left, back or right.')
            supplied = [role for role in ALL_ROLES if role in supplied]
            missing = [role for role in ALL_ROLES if role not in supplied]
            if not missing:
                raise HTTPException(400, 'All four reference views are already supplied; nothing to generate.')
            if any(not SHA256.fullmatch(hashes[role]) for role in supplied):
                raise HTTPException(400, 'Refresh the reference images before generating views.')
            try:
                inference_prompt = engine.clean_prompt(inference_prompt)
                negative_prompt = engine.clean_prompt(negative_prompt, 'negative prompt')
                steps, guidance = engine._sampling(steps, guidance)
                if type(mirror) is not bool:
                    raise ValueError('Choose whether mirroring the known side is allowed.')
            except ValueError as error:
                raise HTTPException(400, str(error)) from error
            async with g['LOCK']:
                if g.get('SHUTTING_DOWN'):
                    raise HTTPException(503, 'Studio is stopping.')
                cap = await asyncio.to_thread(engine.availability, g['ROOT'])
                if not cap.get('available'):
                    raise HTTPException(503, cap.get('reason') or 'View generation is unavailable.')
                checked_root()
                identifier = uuid.uuid4().hex
                candidate = root / identifier
                with TemporaryDirectory(prefix='.views-', dir=root) as temporary:
                    staged = Path(temporary)
                    dimensions, actual_hashes = {}, {}
                    for role in supplied:
                        dimensions[role] = await receive_image(uploads[role], staged / SUPPLIED[role])
                        actual_hashes[role] = await asyncio.to_thread(file_hash, staged / SUPPLIED[role])
                        if actual_hashes[role] != hashes[role]:
                            raise HTTPException(409, 'A supplied reference image changed during upload. Generate views from the current images.')
                    primary = 'front' if 'front' in supplied else supplied[0]
                    shutil.copyfile(staged / SUPPLIED[primary], staged / SOURCE)
                    now = time.time()
                    info = dict(source_kind=KIND, name='Reference views', created=now, expires_at=now + TTL,
                                source_sha256=actual_hashes[primary], source_token=source_token,
                                supplied_roles=supplied, missing_roles=missing,
                                supplied_sha256=actual_hashes,
                                side_angle=side_angle,
                                width=dimensions[primary][0], height=dimensions[primary][1],
                                output_width=RESOLUTION, output_height=RESOLUTION,
                                inference_prompt=inference_prompt,
                                negative_prompt=negative_prompt, steps=steps, guidance=guidance,
                                mirror=mirror, credit_cost=credit_cost())
                    write(staged / 'settings.json', info)
                    write(staged / REQUEST, dict(source_sha256=actual_hashes[primary],
                                        supplied_roles=supplied, missing_roles=missing,
                                        supplied_sha256=actual_hashes, seed=12345,
                                        side_angle=side_angle,
                                        inference_prompt=inference_prompt,
                                        negative_prompt=negative_prompt,
                                        steps=steps, guidance=guidance, mirror=mirror))
                    write(staged / 'status.json', dict(state='queued', stage='Waiting to generate reference views', progress=0, operation=KIND))
                    staged.rename(candidate)
                    ViewDebugLog(candidate, request_id=identifier).event(
                        'request_created', operation=KIND, side_angle=side_angle, mirror=mirror,
                        seed=12345, steps=steps, guidance=guidance,
                        inference_prompt=inference_prompt, negative_prompt=negative_prompt,
                        supplied_roles=supplied, missing_roles=missing, generated_roles=missing,
                        supplied_sha256=actual_hashes,
                        source_sha256=actual_hashes[primary],
                        output_width=RESOLUTION, output_height=RESOLUTION)
                try:
                    if g.get('WORKSPACE_CONFIG'):
                        g['launch_worker'](candidate, SCRIPT)
                    else:
                        studio.workspace.enqueue(identifier)
                except Exception:
                    shutil.rmtree(candidate)
                    raise
                return dict(id=identifier, state='queued', source_sha256=actual_hashes[primary],
                            source_token=source_token, supplied_roles=supplied,
                            missing_roles=missing, generated_roles=missing,
                            supplied_sha256=actual_hashes,
                            side_angle=side_angle, inference_prompt=inference_prompt,
                            negative_prompt=negative_prompt, steps=steps, guidance=guidance,
                            mirror=mirror, status_url=f'/api/image-views/{identifier}',
                            credit_cost=info['credit_cost'], expires_at=info['expires_at'])
        finally:
            for upload in {id(item): item for item in uploads.values() if item is not None}.values():
                await upload.close()

    @app.get('/api/image-views/{identifier}')
    async def status(identifier: str):
        folder, info = lookup(identifier)
        return state(folder, info)

    @app.get('/api/image-views/{identifier}/image/{role}')
    async def image_file(identifier: str, role: str, source_sha256: str = ''):
        folder, info = lookup(identifier)
        if role not in missing_roles(info):
            raise HTTPException(404)
        if source_sha256 != info['source_sha256']:
            raise HTTPException(409, 'These views belong to a different source image.')
        if state(folder, info).get('state') != 'done':
            raise HTTPException(409, 'The generated views are not ready.')
        records = result_views(folder, info)
        if records is None:
            raise HTTPException(409, 'The saved result is incomplete. Generate the views again.')
        record = next(item for item in records if item['role'] == role)
        source, target = folder / SOURCE, folder / OUTPUTS[role]
        if (source.is_symlink() or target.is_symlink() or not source.is_file() or not target.is_file()
                or source.resolve() != source or target.resolve() != target
                or target.stat().st_size > MAX_IMAGE_BYTES
                or await asyncio.to_thread(file_hash, source) != info['source_sha256']
                or await asyncio.to_thread(file_hash, target) != record['sha256']):
            raise HTTPException(409, 'The saved source or generated image changed. Generate the views again.')
        return FileResponse(target, media_type='image/png', filename=role + '-reference.png',
                            headers={'Cache-Control': 'private, no-store', 'ETag': '"' + record['sha256'] + '"'})

    @app.post('/api/image-views/{identifier}/cancel')
    async def cancel(identifier: str):
        async with g['LOCK']:
            folder, info = lookup(identifier)
            if read(folder / 'status.json', {}).get('state') in TERMINAL:
                return dict(ok=True)
            write(folder / 'cancel-requested.json', dict(cancelled=True))
            if g.get('ACTIVE') == identifier and g['active_job'](identifier):
                await asyncio.to_thread(g['stop_worker'])
                handle = g.get('LOG_HANDLE')
                if handle:
                    handle.close()
                    g['LOG_HANDLE'] = None
            for entry in studio.workspace.queue['items']:
                if entry['id'] == identifier:
                    entry['cancelled'] = True
            studio.workspace.save_queue()
            await asyncio.to_thread(discard_outputs, folder)
            write(folder / 'status.json', dict(state='cancelled', stage='View generation cancelled', progress=0, operation=KIND))
            return dict(ok=True)

    g.update(cancel_image_views=cancel, image_views_operation=status)
