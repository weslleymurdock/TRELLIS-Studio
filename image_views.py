"""Generate private candidate reference views with the installed FLUX weights.

Public readiness/input helpers are CPU-only. Generation belongs in Studio's
scheduled isolated worker. Candidates never replace the supplied reference.
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING

import image_clay as base
from image_views_debug import prompt_fields

if TYPE_CHECKING:
    from PIL import Image

METHOD = base.METHOD
RECIPE_VERSION = 2
STEPS = 25
GUIDANCE = 4.0
STEPS_RANGE = (10, 50)
GUIDANCE_RANGE = (1.0, 8.0)
MAX_PROMPT_CHARS = 2000
DEFAULT_SEED = 12345
RESOLUTION = 768
SIDE_ANGLES = (40, 90)
ROLES = ('left', 'back', 'right')
ALL_ROLES = ('front', 'left', 'back', 'right')
MAX_SOURCE_BYTES = base.MAX_SOURCE_BYTES
MAX_SOURCE_PIXELS = base.MAX_SOURCE_PIXELS
MIN_SOURCE_EDGE = base.MIN_SOURCE_EDGE
MAX_ASPECT_RATIO = base.MAX_ASPECT_RATIO
MIN_FREE_RAM = 5 * 1024**3
LICENSE = base.LICENSE
LICENSE_URL = base.LICENSE_URL
BACKGROUND = (128, 128, 128)

# The generic camera/attachment recipe accepted in the local comparison. There
# are no subject names, object classes, accessories or source colors in it.
COMMON_PROMPT = (
    'Exactly the same subject or assembly as the supplied reference views. '
    'Each supplied reference shows the same fixed assembly from its stated camera azimuth. '
    'Move only the camera around one FIXED three-dimensional assembly. '
    'Keep geometry, proportions, pose, articulation, component identities and relative positions unchanged. '
    'Every asymmetric detail stays on the SAME PHYSICAL SIDE of the subject, regardless of its position in the new image. '
    'Each attachment or carried item stays on its ORIGINAL hand, limb, support or mounting point, '
    'with the original grip and relative orientation. If hands exist, each hand keeps its original item. '
    'Never transfer an item to another hand or support. Never mirror, flip, swap sides, duplicate, delete or rearrange parts. '
    'Do not copy the near side to invent the far side. '
    'Allow natural self-occlusion: far-side parts may be partially or completely hidden behind other parts. '
    'Never move, spread or rotate a part, or bring it to the near side, merely to make it visible. '
    'Preserve source identity, colors, materials, surface markings and style. '
    'Infer newly exposed surfaces consistently with the visible construction. '
    'Same camera height, distance, focal length, level horizon and projected subject scale. '
    'Fit the complete projected assembly inside the frame with a small margin. '
    'Neutral dark-gray studio background and soft diffuse lighting. '
    'One subject or assembly, one view, no sheet, text, labels or watermark. '
)
VIEWS_90 = {
    'front': 'Target camera: FRONT, azimuth 0 degrees. Look straight at the front. Strict front view, not three-quarter. ',
    'left': "Target camera: LEFT side, +90 degrees from reference FRONT. The assembly's original front-facing direction now points toward the LEFT edge of this image. Strict side view, not three-quarter. ",
    'back': 'Target camera: BACK, 180 degrees opposite reference FRONT. Look straight toward the rear. Original front-facing surfaces are naturally occluded, not reproduced on the back. Strict rear view, not three-quarter. ',
    'right': "Target camera: RIGHT side, -90 degrees from reference FRONT. The assembly's original front-facing direction now points toward the RIGHT edge of this image. Strict side view, not three-quarter. ",
}


def _check_cancelled(cancelled):
    if cancelled():
        raise InterruptedError('Reference view generation was cancelled.')


def _readable(error):
    return str(error).replace('Clay', 'Reference view').replace('clay', 'reference view')


def _ordinary(path, *, directory=False):
    try:
        return base._ordinary(path, directory=directory)
    except ValueError as error:
        raise ValueError(_readable(error)) from error


def _snapshot(path, cancelled):
    try:
        return base._snapshot(path, cancelled)
    except ValueError as error:
        raise ValueError('The source image changed or is unavailable. Generate views from the current image.') from error


def worker_python(runtime_root):
    try:
        return base.worker_python(runtime_root)
    except ValueError as error:
        raise ValueError(_readable(error)) from error


def _runtime_spec(runtime_root, **options):
    try:
        return base._runtime_spec(runtime_root, **options)
    except ValueError as error:
        raise ValueError(_readable(error)) from error


def _angle(side_angle):
    if type(side_angle) is not int or side_angle not in SIDE_ANGLES:
        raise ValueError('Choose a reference side angle of 40 or 90 degrees.')
    return side_angle


def clean_prompt(value, label='inference prompt'):
    """Validate an optional user prompt for view inference."""
    if value is None:
        return ''
    if not isinstance(value, str):
        raise ValueError(f'Enter the {label} as text.')
    cleaned = ' '.join(value.split())
    if len(cleaned) > MAX_PROMPT_CHARS:
        raise ValueError(f'Keep the {label} to at most {MAX_PROMPT_CHARS} characters.')
    return cleaned


def _sampling(steps, guidance):
    if type(steps) is not int or not STEPS_RANGE[0] <= steps <= STEPS_RANGE[1]:
        raise ValueError(f'Choose between {STEPS_RANGE[0]} and {STEPS_RANGE[1]} inference steps.')
    if isinstance(guidance, bool) or not isinstance(guidance, (int, float)) or not GUIDANCE_RANGE[0] <= float(guidance) <= GUIDANCE_RANGE[1]:
        raise ValueError(f'Choose guidance between {GUIDANCE_RANGE[0]} and {GUIDANCE_RANGE[1]}.')
    return steps, float(guidance)


def azimuths(side_angle=90):
    angle = _angle(side_angle)
    return {'front': 0, 'left': angle, 'back': 180, 'right': -angle}


def _roles(value, label):
    roles = tuple(value or ())
    if not roles or len(set(roles)) != len(roles) or any(role not in ALL_ROLES for role in roles):
        raise ValueError(f'Choose valid {label} reference views.')
    return tuple(role for role in ALL_ROLES if role in roles)


def prompts_for(side_angle=90, user_prompt='', mirror=False, targets=None, supplied_roles=('front',)):
    """Return camera instructions, optionally anchored by user subject details."""
    angle = _angle(side_angle)
    user_prompt = clean_prompt(user_prompt)
    views = dict(VIEWS_90)
    if angle == 40:
        for role, sign in (('left', '+'), ('right', '-')):
            direction = role.upper()
            views[role] = (f'Target camera: {direction} side, {sign}40 degrees from reference FRONT. '
                           f'Turn the camera 40 degrees toward the subject\'s physical {direction} side. '
                           'Three-quarter view at 40 degrees, not a strict side profile. ')
    if type(mirror) is not bool:
        raise ValueError('Choose whether mirroring the known side is allowed.')
    subject = (f'Subject details supplied by the user, describing the same fixed assembly: {user_prompt}. '
               'Use these details only to infer surfaces the supplied references do not show; never contradict '
               'the supplied reference images or move a detail to the opposite physical side. ') if user_prompt else ''
    subject += ('The subject is symmetric: the unseen side may mirror the known side. ' if mirror else
                'ANTI-MIRRORING: the subject is asymmetric. Do not mirror, flip or copy the known side onto '
                'the unseen side, and do not duplicate side-specific parts on both sides. Infer the opposite '
                'side as a different arrangement consistent with the construction and with any subject details '
                'supplied by the user; side-specific components belong only on their original physical side. ')
    targets = _roles(targets or ROLES, 'target')
    supplied_roles = _roles(supplied_roles, 'supplied')
    if set(targets) & set(supplied_roles):
        raise ValueError('Supplied reference views cannot also be generated.')
    angles = azimuths(angle)
    supplied = ('Supplied reference views, in order: ' + ', '.join(
        f'{role} at {angles[role]:+d} degrees' for role in supplied_roles) +
        '. Use every supplied view as evidence for the same fixed assembly; '
        'parts visible in any supplied view keep their original physical side and position. ')
    return {role: 'Generate one image of the complete subject or assembly. ' + views[role] + supplied + subject + COMMON_PROMPT
            for role in targets}


def availability(runtime_root):
    """Read installed pins without importing Pillow, Torch or creating CUDA."""
    report = dict(available=False, reason='', method=METHOD, recipe_version=RECIPE_VERSION,
                  steps=STEPS, guidance=GUIDANCE, seed=DEFAULT_SEED, output_resolution=RESOLUTION,
                  side_angles=list(SIDE_ANGLES), roles=list(ROLES), all_roles=list(ALL_ROLES), supplied_views_supported=True, multi_reference_conditioning=True, prompt_supported=True, mirror_supported=True, mirror_default=False,
                  max_prompt_chars=MAX_PROMPT_CHARS, steps_range=list(STEPS_RANGE),
                  guidance_range=list(GUIDANCE_RANGE), min_free_ram_bytes=MIN_FREE_RAM,
                  max_source_bytes=MAX_SOURCE_BYTES, max_source_pixels=MAX_SOURCE_PIXELS,
                  min_source_edge=MIN_SOURCE_EDGE, max_aspect_ratio=MAX_ASPECT_RATIO,
                  license=LICENSE, license_url=LICENSE_URL)
    try:
        worker_python(runtime_root)
        _runtime_spec(runtime_root)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        report['reason'] = str(error) if isinstance(error, (ValueError, RuntimeError)) else (
            'Install the native UltraTex texture component to generate reference views.')
    else:
        report['available'] = True
    return report


@dataclass
class PreparedSource:
    image: Image.Image
    original_size: tuple
    content_box: tuple
    alpha_composited: bool


def prepare_source(source):
    """Preserve proportions and source framing on a square 768-pixel canvas."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    source = _ordinary(Path(source))
    if not 0 < source.stat().st_size <= MAX_SOURCE_BYTES:
        raise ValueError('Source images must be nonempty and at most 25 MB.')
    try:
        with Image.open(source) as opened:
            if opened.format not in ('PNG', 'JPEG', 'WEBP') or getattr(opened, 'n_frames', 1) != 1:
                raise ValueError('Choose a still PNG, JPEG or WebP image.')
            width, height = opened.size
            if width * height > MAX_SOURCE_PIXELS or min(width, height) < MIN_SOURCE_EDGE:
                raise ValueError('Source images need at least 16 pixels per side and at most 40 megapixels.')
            if max(width, height) / min(width, height) > MAX_ASPECT_RATIO:
                raise ValueError('Source images support aspect ratios up to 8:1.')
            original = ImageOps.exif_transpose(opened).convert('RGBA')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError('The reference image could not be read.') from error
    alpha = original.getchannel('A')
    if alpha.getextrema()[1] == 0:
        raise ValueError('Choose a source image with a visible subject.')
    composited = Image.new('RGBA', original.size, (*BACKGROUND, 255))
    composited.alpha_composite(original)
    fitted = ImageOps.contain(composited.convert('RGB'), (RESOLUTION, RESOLUTION), Image.Resampling.LANCZOS)
    left, top = ((RESOLUTION - edge) // 2 for edge in fitted.size)
    canvas = Image.new('RGB', (RESOLUTION, RESOLUTION), BACKGROUND)
    canvas.paste(fitted, (left, top))
    return PreparedSource(canvas, original.size, (left, top, left + fitted.width, top + fitted.height),
                          alpha.getextrema()[0] < 255)


def _sample(backend, model, reference, text, negative, seed, checkpoint, steps=STEPS, guidance=GUIDANCE):
    """The qualified Euler/CFG sampler, independently anchored to the front."""
    references = list(reference) if isinstance(reference, (list, tuple)) else [reference]
    if not references:
        raise ValueError('At least one supplied reference view is required.')
    torch, device, dtype = backend.torch, references[0].device, backend.torch.bfloat16
    height, width = references[0].shape[-2:]
    count = height * width
    reference = torch.cat([item.flatten(2).transpose(1, 2).to(dtype) for item in references], dim=1)
    positions = torch.cat((base._image_ids(torch, height, width, 0, device),
                           *(base._image_ids(torch, height, width, 10 * (index + 1), device)
                             for index in range(len(references)))), dim=1)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    current = torch.randn((1, 128, height, width), generator=generator, dtype=torch.float32)
    current = current.flatten(2).transpose(1, 2).to(device)
    text, negative = text.to(device, dtype), negative.to(device, dtype)
    text_ids = torch.zeros((1, text.shape[1], 4), device=device)
    text_ids[..., 3] = torch.arange(text.shape[1], device=device)
    negative_ids = torch.zeros((1, negative.shape[1], 4), device=device)
    negative_ids[..., 3] = torch.arange(negative.shape[1], device=device)
    schedule = base.diffusion_schedule(steps, count)
    for index, (now, following) in enumerate(zip(schedule[:-1], schedule[1:]), 1):
        checkpoint(index)
        values = torch.cat((current.to(dtype), reference), dim=1)
        step = torch.full((1,), now, device=device, dtype=dtype)
        positive = model(values, positions, step, text, text_ids, None)[:, :count].float()
        checkpoint(index)
        empty = model(values, positions, step, negative, negative_ids, None)[:, :count].float()
        current = current + (following - now) * (empty + guidance * (positive - empty))
        del values, positive, empty
    return current.transpose(1, 2).reshape(1, 128, height, width).cpu()


def _generate_pixels(prepared_by_role, spec, side_angle, seed, progress, cancelled,
                     user_prompt='', negative_prompt='', steps=STEPS, guidance=GUIDANCE, mirror=False, debug=None,
                     targets=ROLES, supplied_roles=('front',)):
    from PIL import Image

    backend = base._load_backend(spec)
    torch, models = backend.torch, backend.models
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise ValueError('Reference view generation requires the installed CUDA texture runtime.')
    device, dtype = torch.device('cuda:0'), torch.bfloat16
    timings, images = {}, {}
    emit = debug.event if debug is not None else (lambda *a, **k: None)
    composed = prompts_for(side_angle, user_prompt, mirror, targets=targets, supplied_roles=supplied_roles)
    prepared = prepared_by_role[supplied_roles[0]]
    emit('flux_inputs_composed', method=METHOD, recipe_version=RECIPE_VERSION, side_angle=side_angle,
         mirror=mirror, seed=seed, steps=steps, guidance=guidance, resolution=RESOLUTION,
         sampler='euler', scheduler='flux2_empirical', denoise=1.0, reference_position=10,
         user_prompt=user_prompt, negative_prompt=negative_prompt,
         negative_prompt_sha256=prompt_fields('negative', negative_prompt)['prompt_sha256'],
         supplied_roles=list(supplied_roles), generated_roles=list(targets), missing_roles=list(targets),
         reference_count=len(supplied_roles), reference_positions=[10 * (i + 1) for i in range(len(supplied_roles))],
         prompts=[prompt_fields(role, composed[role]) for role in targets],
         model_sha256=getattr(spec, 'hashes', None),
         source_size=list(prepared.original_size), processing_size=list(prepared.image.size),
         content_box=list(prepared.content_box), alpha_composited=prepared.alpha_composited)

    def checkpoint(message=None, percentage=None):
        _check_cancelled(cancelled)
        if backend.psutil.virtual_memory().available < MIN_FREE_RAM:
            raise ValueError('Reference view generation needs at least 5 GB of free system memory.')
        if message is not None:
            progress(message, round(percentage, 1))

    def timed(name, start):
        torch.cuda.synchronize()
        timings[name] = round(perf_counter() - start, 3)

    checkpoint('Loading the local reference-view text encoder', 4)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        with torch.inference_mode():
            start = perf_counter()
            encoder, embedding = models.load_qwen_text(spec.assets, backend.dequant, device=device,
                                                       dtype=torch.float32)
            timed('text_encoder_load', start)
            start = perf_counter()
            texts = {}
            for index, (role, prompt) in enumerate((('negative', negative_prompt), *composed.items())):
                checkpoint('Encoding the reference-view instructions', 6 + index)
                tokens = models.text_prompt_tokens(prompt, spec.runtime / 'tokenizer')
                texts[role] = models.encode_qwen_clip(encoder, embedding, tokens, device=device,
                                                     dtype=torch.float32).cpu()
                emit('flux_prompt_encoded', **prompt_fields(role, prompt),
                     token_count=int(tokens.shape[-1]) if hasattr(tokens, 'shape') else None,
                     embedding_shape=list(texts[role].shape))
            timed('text_encoding', start)
            del encoder, embedding
            gc.collect()
            torch.cuda.empty_cache()
            checkpoint('Encoding the supplied reference images', 11)
            start = perf_counter()
            vae = base._load_base_vae(backend, spec.assets).to(device)
            reference = []
            for role in supplied_roles:
                pixels = torch.from_numpy(backend.np.asarray(prepared_by_role[role].image, dtype=backend.np.float32) / 255)[None]
                reference.append(vae.encode(pixels.to(device)).cpu())
                del pixels
            vae.to('cpu')
            torch.cuda.empty_cache()
            timed('reference_encoding', start)
            emit('reference_encoded', supplied_roles=list(supplied_roles), reference_count=len(reference), latent_shapes=[list(item.shape) for item in reference], seconds=timings.get('reference_encoding'))
            checkpoint('Loading the local reference-view generator', 13)
            start = perf_counter()
            model = models.load_klein_gguf(spec.assets, backend.flux_source, backend.dequant, None,
                                           device=device, dtype=dtype, token_chunk=4096)
            if any(getattr(module, 'adapter', None) is not None for module in model.modules()):
                raise ValueError('The reference-view generator unexpectedly loaded a texture adapter.')
            backend.flux_source._SPARSE_ATTENTION = None
            timed('backbone_load', start)
            emit('flux_backbone_loaded', seconds=timings.get('backbone_load'), model_sha256=getattr(spec, 'hashes', None))
            for view_index, role in enumerate(targets):
                base_progress = 14 + view_index * (81 / max(1, len(targets)))
                def sample_progress(step):
                    checkpoint(f'Creating {role} reference ({step}/{steps})',
                               base_progress + (81 / max(1, len(targets)) - 3) * (step - 1) / steps)
                emit('view_sampling_started', role=role, seed=seed, steps=steps, guidance=guidance,
                     mirror=mirror, **{k: v for k, v in prompt_fields(role, composed[role]).items() if k != 'role'})
                start = perf_counter()
                latent = _sample(backend, model, [item.to(device, dtype) for item in reference], texts[role], texts['negative'],
                                 seed, sample_progress, steps, guidance)
                timed(role + '_sampling', start)
                emit('view_sampling_finished', role=role, seconds=timings.get(role + '_sampling'))
                checkpoint('Decoding the ' + role + ' reference', base_progress + 81 / max(1, len(targets)) - 2)
                start = perf_counter()
                pixels = vae.to(device).decode(latent.to(device, dtype))[0].cpu().float().numpy()
                images[role] = Image.fromarray(backend.np.uint8(backend.np.clip(pixels * 255 + .5, 0, 255)))
                vae.to('cpu')
                del pixels, latent
                gc.collect()
                torch.cuda.empty_cache()
                timed(role + '_decoding', start)
                emit('view_decoded', role=role, width=images[role].width, height=images[role].height, seconds=timings.get(role + '_decoding'))
            del model, reference, texts, vae
            gc.collect()
            torch.cuda.empty_cache()
            return images, dict(timings_seconds=timings,
                                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
    except torch.cuda.OutOfMemoryError as error:
        raise ValueError('Reference view generation exceeded the available GPU memory.') from error
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def generate_views(source, output_dir, *, runtime_root, side_angle=90, seed=DEFAULT_SEED,
                   user_prompt='', negative_prompt='', steps=STEPS, guidance=GUIDANCE, mirror=False,
                   progress=None, cancelled=None, debug=None):
    """Generate only missing views from one or more supplied reference views.

    ``source`` is either a single front-reference path (legacy) or a mapping
    of role to path for any nonempty proper subset of ALL_ROLES. Supplied
    views are preserved unchanged and condition every generated view.
    """
    progress, cancelled = progress or (lambda *_: None), cancelled or (lambda: False)
    emit = debug.event if debug is not None else (lambda *a, **k: None)
    _check_cancelled(cancelled)
    side_angle = _angle(side_angle)
    user_prompt = clean_prompt(user_prompt)
    negative_prompt = clean_prompt(negative_prompt, 'negative prompt')
    steps, guidance = _sampling(steps, guidance)
    if type(seed) is not int or not 0 <= seed <= 2147483647:
        raise ValueError('Choose a reference-view seed between 0 and 2147483647.')
    supplied = {'front': source} if not isinstance(source, dict) else dict(source)
    supplied_roles = _roles(tuple(supplied), 'supplied')
    targets = tuple(role for role in ALL_ROLES if role not in supplied_roles)
    if not targets:
        raise ValueError('All four reference views are already supplied; nothing to generate.')
    sources = {}
    for role in supplied_roles:
        path = _ordinary(Path(supplied[role]))
        if not 0 < path.stat().st_size <= MAX_SOURCE_BYTES:
            raise ValueError('Source images must be nonempty and at most 25 MB.')
        sources[role] = path
    output_dir = _ordinary(Path(output_dir), directory=True)
    targets_by_role = {role: output_dir / (role + '.png') for role in targets}
    if any(path.exists() or path.is_symlink() or path in sources.values()
           for path in targets_by_role.values()):
        raise ValueError('Reference-view outputs must be new files and preserve their sources.')
    start = perf_counter()
    before = {role: _snapshot(path, cancelled) for role, path in sources.items()}
    prepared = {role: prepare_source(path) for role, path in sources.items()}
    primary = 'front' if 'front' in sources else supplied_roles[0]
    emit('generation_started', supplied_roles=list(supplied_roles), generated_roles=list(targets),
         missing_roles=list(targets),
         supplied=[dict(role=role, source_path=str(sources[role]), source_sha256=before[role][-1],
                        source_bytes=sources[role].stat().st_size,
                        source_size=list(prepared[role].original_size)) for role in supplied_roles],
         side_angle=side_angle, mirror=mirror, seed=seed, steps=steps, guidance=guidance,
         user_prompt=user_prompt, negative_prompt=negative_prompt, output_dir=str(output_dir))
    progress('Checking the local reference-view generator', 2)
    spec = _runtime_spec(runtime_root, verify_weights=True, cancelled=cancelled)
    _check_cancelled(cancelled)
    work = output_dir / 'work'
    work.mkdir(exist_ok=True)
    _ordinary(work, directory=True)
    published = []
    try:
        with TemporaryDirectory(prefix='image-views-', dir=work) as temporary:
            images, details = _generate_pixels(
                prepared, spec, side_angle, seed, progress, cancelled, user_prompt,
                negative_prompt, steps, guidance, mirror, debug=debug,
                targets=targets, supplied_roles=supplied_roles)
            _check_cancelled(cancelled)
            if set(images) != set(targets):
                raise ValueError('The reference-view generator returned an incomplete set of images.')
            views, angles = [], azimuths(side_angle)
            for role, target in targets_by_role.items():
                _check_cancelled(cancelled)
                image = images[role]
                if image.size != (RESOLUTION, RESOLUTION):
                    raise ValueError('The reference-view generator returned unexpected image dimensions.')
                candidate = Path(temporary) / target.name
                image.convert('RGB').save(candidate, format='PNG')
                if candidate.stat().st_size > MAX_SOURCE_BYTES:
                    raise ValueError('A generated view exceeds the 25 MB reference limit.')
                record = dict(role=role, filename=target.name, origin='generated',
                              sha256=base._file_sha(candidate, cancelled),
                              width=RESOLUTION, height=RESOLUTION, azimuth=angles[role])
                views.append(record)
                emit('view_output_ready', output_path=str(target),
                     output_bytes=candidate.stat().st_size, **record)
            if before != {role: _snapshot(path, cancelled) for role, path in sources.items()}:
                raise ValueError('The source image changed while generating views.')
            for index, (role, target) in enumerate(targets_by_role.items()):
                progress('Saving the ' + role + ' reference', 96 + index)
                _check_cancelled(cancelled)
                if target.exists() or target.is_symlink():
                    raise ValueError('A reference-view output file already exists.')
                with target.open('xb') as output:
                    published.append(target)
                    with (Path(temporary) / target.name).open('rb') as candidate:
                        shutil.copyfileobj(candidate, output, length=1024**2)
            progress('Reference views ready for review', 100)
            _check_cancelled(cancelled)
            if before != {role: _snapshot(path, cancelled) for role, path in sources.items()}:
                raise ValueError('The source image changed while generating views.')
        supplied_views = [dict(role=role, origin='supplied', azimuth=angles[role],
                               sha256=before[role][-1],
                               width=prepared[role].original_size[0],
                               height=prepared[role].original_size[1])
                          for role in supplied_roles]
        emit('generation_finished', elapsed_seconds=round(perf_counter() - start, 3),
             supplied_roles=list(supplied_roles), generated_roles=list(targets),
             views=views, supplied_views=supplied_views, **details)
        return dict(state='done', method=METHOD, recipe_version=RECIPE_VERSION,
                    side_angle=side_angle, seed=seed, steps=steps, guidance=guidance,
                    resolution=RESOLUTION, user_prompt=user_prompt, mirror=mirror,
                    prompts=prompts_for(side_angle, user_prompt, mirror, targets=targets,
                                        supplied_roles=supplied_roles),
                    negative_prompt=negative_prompt, sampler='euler',
                    scheduler='flux2_empirical', denoise=1.0,
                    reference_positions=[10 * (i + 1) for i in range(len(supplied_roles))],
                    supplied_roles=list(supplied_roles), generated_roles=list(targets),
                    missing_roles=list(targets), supplied_views=supplied_views,
                    source_sha256=before[primary][-1],
                    supplied_sha256={role: before[role][-1] for role in supplied_roles},
                    source_unchanged=True,
                    source_size=list(prepared[primary].original_size),
                    processing_size=list(prepared[primary].image.size),
                    content_box=list(prepared[primary].content_box),
                    alpha_composited=prepared[primary].alpha_composited, alpha_restored=False,
                    adapters_applied=False, texture_decoder_applied=False,
                    model_sha256=spec.hashes, views=views,
                    elapsed_seconds=round(perf_counter() - start, 3), **details)
    except Exception as error:
        if debug is not None:
            debug.error('generation_failed', error, mirror=mirror, seed=seed, steps=steps,
                        guidance=guidance, supplied_roles=list(supplied_roles),
                        generated_roles=list(targets))
        for path in published:
            if not path.is_symlink():
                path.unlink(missing_ok=True)
        raise
