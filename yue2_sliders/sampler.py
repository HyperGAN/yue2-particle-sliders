"""YuE2 on the shared particle-slider sample + merge core.

``Yue2Sampler`` (``yue2-3b``) and ``Yue2FtwSampler`` (``yue2-ftw-4.6b``) plug
the product's existing native renderer, ``yue2_sliders.merge_sample``, into
``particle_sliders.sampling``. Core resolves the sliders (platform ids, local
files, cached digests), combines repeats, expands saved unions and reads each
adapter's searched alpha, so every leaf reaches this module at its final dose
``strength x alpha``.

The YuE2 runtime already composes several adapters additively (a signed exact
union renders each leaf at its own weight), so the composition is ``rack``:

* no slider renders the base model;
* one slider renders that file at its dose;
* two or more are written into a temporary exact union whose weights are the
  doses, rendered at strength 1.0 -- the same route sliders.ntcai.xyz takes,
  except that the doses here carry each slider's searched alpha.

Each render runs ``python -m yue2_sliders.merge_sample`` in a fresh process,
as the site's worker does, so the RAW numerics profile is set before CUDA
starts and the GPU is released when the song is written. Nothing stays
resident between renders.

This module imports neither torch nor the YuE2 runtime: the header checks
below read safetensors JSON headers only, so agents and the site can describe
and validate sliders without a GPU environment.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from particle_sliders.sampling import RequestError, Sampler, SamplerInfo

from .defaults import MODEL_ID, PROJECTIONS, UPSTREAM_REVISION, VAE_ID

MODEL = "yue2-3b"
FTW_MODEL = "yue2-ftw-4.6b"

# Paired audio RAW formats (particle_sliders.joint2_audio / anima_v2_audio FORMAT).
JOINT2_AUDIO_FORMAT = "particle-sliders/audio-joint2-raw-v1"
CYCLE28_AUDIO_FORMAT = "particle-sliders/audio-cycle28-raw-v1"
PAIRED_FORMATS = (JOINT2_AUDIO_FORMAT, CYCLE28_AUDIO_FORMAT)
# Published routed AR release weights (yue2_sliders.merge.RELEASE_FORMATS).
RELEASE_FORMATS = ("yue2-particle-sliders-routed-ar-v1", "conceptmod-yue2-routed-particle-ar-v1")
# FTW 4.6B (yue2_sliders.ftw). tests/test_sampler.py checks these against the
# torch modules whenever torch is installed.
FTW_MODEL_ID = "goldhub/YuE2-RS-FTW-4.6B"
FTW_REVISION = "532edc584eb7d3f127980003462b28f07efb4791"
FTW_FORMAT = "yue2-ftw-joint2-shared-net-raw-v1"
FTW_ROUTED_FORMAT = "yue2-ftw-joint-raw-v1"
FTW_FORMULATION = "particle-joint2-r16-v1"
FTW_ARCHIVED_FORMULATION = "particle-joint-1600-v1"
FTW_COHORTS = ((FTW_FORMAT, FTW_FORMULATION), (FTW_ROUTED_FORMAT, FTW_FORMULATION),
               (FTW_ROUTED_FORMAT, FTW_ARCHIVED_FORMULATION))
FTW_LAYERS = 38
FTW_IDENTITY = {
    "files": {"model.safetensors": {
        "bytes": 9274907648,
        "sha256": "c996d2905b2e7971e362a615dcdd152cf5cd51e19588f6658bca6068bd2079ae"}},
    "config_sha256": "8661be8f01a6b4a62de1cf14e6c29d322d1e58f916487041a74446d41955b716",
}
# Studio's music Vibe search; its sliders replay under the strict RAW profile.
MUSIC_VIBE_METHOD = "music-development-search"
MAX_HEADER = 100 * 1024 * 1024
FLOATS = ("F32", "F16", "BF16", "F64")
NATIVE_OPTIONS = ("cache_dir", "revision", "vae_revision", "device", "memory_budget_gib", "ffmpeg")

COMFY_NOTE = ("ComfyUI runs YuE2 3B natively from an INT8 'convrot' checkpoint. Particle sliders "
              "are fit on the BF16 weights and do not match those layers, so there is no "
              "native Apply hook: use the shared 'Particle Slider Sample' node, which renders "
              "through this sampler's BF16 runtime inside ComfyUI's Python.")


def read_header(path):
    """The safetensors JSON header of ``path`` (tensors are never read)."""
    with Path(path).open("rb") as stream:
        head = stream.read(8)
        if len(head) != 8:
            raise ValueError("not a safetensors file")
        size = struct.unpack("<Q", head)[0]
        if not 0 < size <= MAX_HEADER:
            raise ValueError("not a safetensors file")
        header = json.loads(stream.read(size))
    if not isinstance(header, dict):
        raise ValueError("not a safetensors file")
    return header


def is_raw_packet(path):
    """A modern torch.save ZIP (YuE2 RAW response packet), not safetensors."""
    with Path(path).open("rb") as stream:
        return stream.read(2) == b"PK"


def _record(metadata, key):
    try:
        record = json.loads(metadata[key])
    except (KeyError, TypeError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def _tensors(header):
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    for name, entry in tensors.items():
        shape = entry.get("shape") if isinstance(entry, dict) else None
        if (not isinstance(shape, list) or entry.get("dtype") not in FLOATS
                or any(type(n) is not int or n < 0 for n in shape)):
            raise ValueError(f"adapter tensor {name} is not a floating-point tensor")
    if not tensors:
        raise ValueError("adapter holds no tensors")
    return tensors


def _paired_layout(tensors, targets):
    """[(target, in, out)] from the shared-net branch shapes, as the site's audio merge checks."""
    if not isinstance(targets, list) or not targets or any(not isinstance(t, str) or not t for t in targets):
        raise ValueError("adapter record lists no attention projections")
    layout = []
    for target in targets:
        key = "adapters." + target.replace(".", "-")
        down = tensors.get(key + ".down.weight", {}).get("shape")
        up = tensors.get(key + ".up.weight", {}).get("shape")
        if (not down or not up or len(down) != 2 or len(up) != 2 or min(*down, *up) < 1
                or down[0] != up[1]):
            raise ValueError(f"adapter is missing the branch for {target}")
        layout.append([target, down[1], up[0]])
    return layout


def _completed(record):
    steps = record.get("completed_steps")
    if type(steps) is not int or steps < 1:
        raise ValueError("adapter is not a completed fit")


def validate_paired(record, tensors, model):
    """A Studio prompt-pair or music Vibe audio RAW (joint2 or archived cycle28)."""
    if record.get("format") not in PAIRED_FORMATS:
        raise ValueError("unsupported YuE2 audio slider format")
    if record.get("model") != model:
        raise ValueError(f"slider was trained on {record.get('model')!r}, not {model}")
    if not record.get("base") or not isinstance(record.get("formulation"), str):
        raise ValueError("audio slider does not identify its base model and formulation")
    _completed(record)
    layout = _paired_layout(tensors, record.get("targets"))
    # The site mixes prompt-pair and Vibe sliders on one model: only the frozen
    # base and the projection layout are shared (scripts/studio_audio_merge.py).
    return {"kind": "paired-audio", "model": model, "base": record["base"], "layout": layout}


def validate_release(record, tensors):
    """Published routed AR release weights (yue2_sliders.merge._release, header part)."""
    if record.get("format") not in RELEASE_FORMATS:
        raise ValueError("unsupported YuE2 release format")
    if record.get("model_id") != MODEL_ID or record.get("upstream_revision") != UPSTREAM_REVISION:
        raise ValueError("release weights are for another YuE2 checkpoint")
    arch = record.get("architecture")
    count = arch.get("num_hidden_layers") if isinstance(arch, dict) else None
    if type(count) is not int or not 1 <= count <= 128:
        raise ValueError("release weights record no YuE2 architecture")
    paths = [f"model.layers.{i}.self_attn.{n}" for i in range(count) for n in PROJECTIONS]
    if record.get("targets") != paths:
        raise ValueError("release target set differs from YuE2 AR attention")
    for path in paths:
        prefix = "adapters." + path.replace(".", "-")
        down = tensors.get(prefix + ".lora_down.weight", {}).get("shape")
        up = tensors.get(prefix + ".lora_up.weight", {}).get("shape")
        alpha = tensors.get(prefix + ".alpha", {}).get("shape")
        if not down or not up or alpha != [] or len(down) != 2 or len(up) != 2 or down[0] != up[1]:
            raise ValueError(f"release weights are missing the branch for {path}")
    if not record.get("dummy") and not record.get("model_identity"):
        raise ValueError("published YuE2 weights must identify the frozen model")
    return {"kind": "release", **{k: record.get(k) for k in (
        "model_id", "model_identity", "architecture", "upstream_revision", "dummy")}}


def validate_ftw(record, tensors):
    """An FTW 4.6B adapter (yue2_sliders.ftw.validate, header part)."""
    paths = [f"model.layers.{i}.self_attn.{n}" for i in range(FTW_LAYERS) for n in PROJECTIONS]
    if (record.get("model") != FTW_MODEL
            or (record.get("format"), record.get("formulation")) not in FTW_COHORTS
            or record.get("revision") != FTW_REVISION or record.get("base") != FTW_IDENTITY
            or record.get("targets") != paths):
        raise ValueError("expected a joint FTW adapter for the pinned 38-layer checkpoint")
    _completed(record)
    if record["format"] == FTW_FORMAT:
        _paired_layout(tensors, paths)
    # One rack shares one format and formulation (yue2_sliders.ftw.release_rack).
    return {k: record[k] for k in ("format", "model", "revision", "base", "formulation", "targets")}


def validate_header(path, model):
    """Native cohort identity of one YuE2 adapter, from its header alone."""
    header = read_header(path)
    metadata = header.get("__metadata__") or {}
    tensors = _tensors(header)
    audio = _record(metadata, "audio_slider")
    if model == FTW_MODEL:
        if audio is None:
            raise ValueError("not a YuE2 FTW adapter")
        return validate_ftw(audio, tensors)
    if model != MODEL:
        raise ValueError(f"not a YuE2 model: {model}")
    if audio is not None:
        return validate_paired(audio, tensors, model)
    release = _record(metadata, "yue2_particle_sliders") or _record(metadata, "conceptmod")
    if release is not None:
        return validate_release(release, tensors)
    raise ValueError("not a YuE2 adapter (no audio_slider or release record)")


def music_vibe(path):
    """True for a Studio music Vibe slider, which replays under the strict RAW profile."""
    try:
        record = _record(read_header(path).get("__metadata__") or {}, "audio_slider") or {}
    except (OSError, ValueError, struct.error):
        return False
    detail = record.get("alpha_detail")
    return isinstance(detail, dict) and detail.get("method") == MUSIC_VIBE_METHOD


class Yue2Sampler(Sampler):
    info = SamplerInfo(
        model=MODEL, name="YuE2 3B Fullsong", modality="audio", outputs=("mp3",),
        composition="rack", aliases=("yue2", "yue-2-3b"), merge_modes=("exact",),
        options={
            "lyrics": {"type": "string", "default": "[Instrumental]",
                       "help": "Song lyrics with YuE2 section tags; instrumental when omitted"},
            "duration_sec": {"type": "number", "default": 120.0, "help": "Seconds of music (25 tokens per second)"},
            "format": {"type": "string", "default": "mp3", "enum": ["mp3"]},
            "deterministic": {"type": "boolean", "default": False,
                              "help": "Force the strict RAW numerics profile (automatic for RAW packets "
                                      "and music Vibe sliders)"},
        },
        adapter_formats=(JOINT2_AUDIO_FORMAT, CYCLE28_AUDIO_FORMAT, *RELEASE_FORMATS,
                         "yue2-raw-response-packet", "particle-slider-native-union-v1"),
        comfyui="plugin",
        links={
            "code": "https://github.com/HyperGAN/yue2-particle-sliders",
            "sampler": "https://github.com/HyperGAN/yue2-particle-sliders/blob/main/yue2_sliders/sampler.py",
            "renderer": "https://github.com/HyperGAN/yue2-particle-sliders/blob/main/yue2_sliders/merge_sample.py",
            "model": f"https://huggingface.co/{MODEL_ID}",
            "vae": f"https://huggingface.co/{VAE_ID}",
            "sliders": "https://sliders.ntcai.xyz",
            "comfyui": "particle_sliders.sampling.comfy:ParticleSliderSample",
        },
        notes=(
            "Dose = strength x the slider's searched alpha; strength 1.0 is the calibrated best.",
            "The native runtime composes sliders additively: two or more render as one exact "
            "union weighted by their doses, at strength 1.0.",
            "Merges are exact unions only; a saved union renders exactly like its rack.",
            "Each render runs yue2_sliders.merge_sample in a fresh process (nothing stays resident). "
            "Set native options (cache_dir, device, revision, ...) in YUE2_SAMPLER_OPTIONS as JSON.",
            "RAW response packets are torch ZIPs: validating them needs the product's torch runtime.",
            COMFY_NOTE,
        ),
    )
    #: The renderer argv; the request goes to its stdin as JSON.
    command = (sys.executable, "-m", "yue2_sliders.merge_sample")

    def runtime_options(self):
        raw = os.environ.get("YUE2_SAMPLER_OPTIONS", "").strip()
        try:
            options = json.loads(raw) if raw else {}
        except ValueError as error:
            raise RequestError("YUE2_SAMPLER_OPTIONS must be a JSON object") from error
        if not isinstance(options, dict) or set(options) - set(NATIVE_OPTIONS):
            raise RequestError(f"YUE2_SAMPLER_OPTIONS takes {', '.join(NATIVE_OPTIONS)}")
        return options

    def scene(self, request):
        options = dict(request.options)
        unknown = set(options) - set(self.info.options)
        if unknown:
            raise RequestError(f"{self.info.model} has no option {', '.join(sorted(unknown))}")
        if request.negative_prompt:
            raise RequestError("YuE2 takes a style and lyrics only, no negative prompt")
        lyrics = options.get("lyrics", self.info.options["lyrics"]["default"])
        duration = options.get("duration_sec", self.info.options["duration_sec"]["default"])
        if not isinstance(lyrics, str):
            raise RequestError("lyrics must be text")
        if (isinstance(duration, bool) or not isinstance(duration, (int, float))
                or not math.isfinite(duration) or not 0 < duration <= 600):
            raise RequestError("duration_sec must be between 0 and 600 seconds")
        if not isinstance(options.get("deterministic", False), bool):
            raise RequestError("deterministic must be true or false")
        return {"prompt": request.prompt, "lyrics": lyrics, "seed": request.seed,
                "duration_sec": float(duration), "modality": "audio"}

    def validate_adapter(self, path, model):
        if model != self.info.model:
            raise ValueError(f"this sampler serves {self.info.model}, not {model}")
        if is_raw_packet(path):
            if model != MODEL:
                raise ValueError("RAW response packets are YuE2 3B only")
            try:
                from .merge import validate  # torch: the packet is a torch ZIP
            except ImportError as error:
                raise ValueError("validating a YuE2 RAW packet needs the product's torch runtime") from error
            return validate(path, model)
        return validate_header(path, model)

    def native_request(self, request, rack, output, adapter, strength):
        options = self.runtime_options()
        if self.info.model == MODEL and "revision" not in options and any(
                is_raw_packet(leaf.path) for leaf in rack):
            from .native_assets import MODEL_REVISION  # torch-free constants

            options["revision"] = MODEL_REVISION  # RAW renders need the exact revision
        native = {"model": self.info.model, "options": options, "scene": self.scene(request),
                  "adapter": str(adapter) if adapter else None, "strength": strength,
                  "output": str(output)}
        if request.options.get("deterministic") or any(music_vibe(leaf.path) for leaf in rack):
            native["strict_music_vibe"] = True
        return native

    def render(self, request, rack, output):
        self.scene(request)  # refuse bad options before any file is written
        with tempfile.TemporaryDirectory(prefix="yue2-rack-") as scratch:
            if not rack:
                adapter, strength, route = None, 0.0, "base"
            elif len(rack) == 1:
                adapter, strength, route = rack[0].path, rack[0].dose, "single"
            else:
                from particle_slider_merging.union import write_union

                adapter, strength, route = Path(scratch) / "rack.safetensors", 1.0, "union"
                write_union({"model": self.info.model, "output": str(adapter),
                             "sources": [{"path": str(leaf.path), "weight": leaf.dose} for leaf in rack]},
                            validate=self.validate_adapter)
            native = self.native_request(request, rack, output, adapter, strength)
            receipt = self.run_native(native)
        if receipt.get("output") != str(output) or not Path(output).is_file():
            raise RuntimeError("the YuE2 renderer returned an invalid receipt")
        return {"nsfw_level": receipt.get("nsfw_level", "safe"), "route": route,
                "native_strength": strength, "duration_sec": native["scene"]["duration_sec"],
                "strict_numerics": bool(native.get("strict_music_vibe"))}

    def run_native(self, native):
        """Render in a fresh process, exactly as sliders.ntcai.xyz's worker does."""
        done = subprocess.run(list(self.command), input=json.dumps(native), text=True,
                              stdout=subprocess.PIPE, check=True)
        lines = done.stdout.strip().splitlines()
        if not lines:
            raise RuntimeError("the YuE2 renderer printed no receipt")
        return json.loads(lines[-1])

    def health(self):
        return {"model": self.info.model, "status": "ok", "resident": False}


class Yue2FtwSampler(Yue2Sampler):
    info = SamplerInfo(
        model=FTW_MODEL, name="YuE2 RS FTW 4.6B", modality="audio", outputs=("mp3",),
        composition="rack", aliases=("yue2-ftw", "yue2-rs-ftw-4.6b"), merge_modes=("exact",),
        options=Yue2Sampler.info.options,
        adapter_formats=(FTW_FORMAT, FTW_ROUTED_FORMAT, "particle-slider-native-union-v1"),
        comfyui="plugin",
        links={
            "code": "https://github.com/HyperGAN/yue2-particle-sliders",
            "sampler": "https://github.com/HyperGAN/yue2-particle-sliders/blob/main/yue2_sliders/sampler.py",
            "renderer": "https://github.com/HyperGAN/yue2-particle-sliders/blob/main/yue2_sliders/merge_sample.py",
            "model": f"https://huggingface.co/{FTW_MODEL_ID}",
            "vae": f"https://huggingface.co/{VAE_ID}",
            "sliders": "https://sliders.ntcai.xyz",
            "comfyui": "particle_sliders.sampling.comfy:ParticleSliderSample",
        },
        notes=(
            "Dose = strength x the slider's searched alpha; strength 1.0 is the calibrated best.",
            "Sliders in one rack share one FTW format and formulation; two or more render as one "
            "exact union weighted by their doses, at strength 1.0.",
            "Merges are exact unions only; a saved union renders exactly like its rack.",
            f"Needs the pinned FTW snapshot {FTW_REVISION}. Each render runs "
            "yue2_sliders.merge_sample in a fresh process; native options go in YUE2_SAMPLER_OPTIONS.",
            "ComfyUI has no native FTW 4.6B loader for these sliders: use the shared 'Particle "
            "Slider Sample' node, which renders through this sampler.",
        ),
    )
