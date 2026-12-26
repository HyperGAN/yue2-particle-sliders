"""Render a base, single adapter or signed union through YuE2's AR, NAR and VAE."""

import gc
import json
import math
import os
import subprocess
import sys
from contextlib import ExitStack, nullcontext, redirect_stdout
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from . import ftw
from .defaults import MODEL_ID, VAE_ID
from .merge import MODEL, is_raw, open_merged, release_rack
from .native_assets import MODEL_REVISION
from .prompts import sound_only


def encoder(options):
    return (
        options.get("ffmpeg")
        or which("ffmpeg")
        or str(Path(sys.executable).with_name("ffmpeg"))
    )


def check(request):
    """Check the staged model, decoder, sampler imports and MP3 encoder before dispatch."""
    import soundfile
    import torch
    from safetensors import safe_open
    from yue2 import YuE2Pipeline
    from yue2.storage import resolve_model

    if (
        request["model"] not in (MODEL, ftw.MODEL)
        or not callable(YuE2Pipeline.from_pretrained)
        or not soundfile.check_format("WAV")
    ):
        raise ValueError("Incomplete YuE2 waveform runtime")
    options = request.get("options", {})
    device = torch.device(options.get("device", "cuda:0"))
    if device.type == "cuda" and (device.index or 0) >= torch.cuda.device_count():
        raise ValueError("Configured YuE2 GPU is unavailable")
    is_ftw = request["model"] == ftw.MODEL
    if is_ftw:
        ftw.staged_model(options)
    base_model = ftw.MODEL_ID if is_ftw else MODEL_ID
    for model, revision_key in ((base_model, "revision"), (VAE_ID, "vae_revision")):
        folder = Path(
            resolve_model(
                model,
                revision=ftw.REVISION if is_ftw and revision_key == "revision" else options.get(revision_key),
                cache_dir=options.get("cache_dir"),
                local_files_only=True,
            )
        )
        for path in ("config.json", "weights_manifest.json"):
            if not (folder / path).is_file():
                raise FileNotFoundError(folder / path)
        manifest = json.loads((folder / "weights_manifest.json").read_text())
        shards = set(folder.glob("*.safetensors"))
        if not shards or {entry.name for entry in shards} != set(manifest["files"]):
            raise ValueError(f"Incomplete local {model} weights")
        for path in shards:
            if path.stat().st_size != manifest["files"][path.name]["bytes"]:
                raise ValueError(f"Incomplete local {model} shard {path.name}")
            with safe_open(str(path), framework="pt", device="cpu") as f:
                if not f.keys():
                    raise ValueError(f"Empty local {model} weight file")
    return {
        "ready": "libmp3lame"
        in subprocess.check_output(
            [encoder(options), "-hide_banner", "-encoders"], text=True
        )
    }


def _configure_raw_worker():
    """Select the recorded RAW math policy before this worker starts CUDA."""
    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("Set the YuE2 RAW profile before initializing CUDA")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)


def _synthesize(pipe, song, *, tokens, strength, adapter, raw, union, is_ftw, opts, device):
    """Keep the adapter and the AR model alive through the final synthesis call."""
    with ExitStack() as stack:
        def scale(value):
            return nullcontext()

        if raw:
            # Both strengths use the same source-bound model and native sampler.
            from particle_sliders.inference import open_inference

            runtime_opts = {
                k: v for k, v in opts.items() if k in ("cache_dir", "revision")
            }
            runtime_opts["device"] = device
            from particle_sliders.inference import read_inference
            paired = None if union else read_inference(adapter)["specification"]["backend"]
            v2 = paired in ("yue2-joint2", "yue2-anima-v2")
            if paired == "yue2-joint2":
                from .joint2 import INFERENCE
            elif v2:
                from .anima_v2 import INFERENCE
            session = stack.enter_context(
                (open_merged if union else open_inference)(
                    adapter,
                    options=runtime_opts,
                    operation="response",
                    **({"backend": INFERENCE} if v2 else dict(native_request={"token_ids": [1]})),
                )
            )
            native = session.binding.audio_native if v2 else session.binding.response.__self__
            if native.backend.dummy or native.backend.identity != pipe.weights["mot"]:
                raise ValueError(
                    "YuE2 audio pipeline and native adapter have different model identities"
                )
            pipe._model = native.model
            scale = session.binding.network.scaled
        elif adapter is not None:
            runtime = SimpleNamespace(
                model=pipe._load_model(), dummy=False, identity=pipe.weights["mot"]
            )
            rack = ftw.release_rack if is_ftw else release_rack
            scale = stack.enter_context(rack(runtime, [(adapter, 1.0)]))
        with scale(strength):
            plan = pipe.plan(request=song)
            semantic = pipe.generate_semantic(
                plan, sampling={"max_tokens": tokens, "min_tokens": tokens}
            )
        with scale(0):
            return semantic, pipe.synthesize(semantic)


def release_for_decode(pipe):
    """Drop the owned AR model before YuE2 can copy its weights to host RAM.

    The caller has finished sampling every latent and exited all adapter scopes.
    YuE2's decoder loads its own VAE. Leaving a model in the pipeline would
    make decode() move it to the CPU even though no further AR work remains.
    """
    pipe._model = None
    # Some model callbacks create cycles that outlive the binding scope.
    gc.collect()


def sample(request, *, configure_raw_worker=False):
    import soundfile as sf
    from particle_slider_merging.union import is_union, open_union
    from yue2 import YuE2Pipeline
    from yue2.protocol import SongRequest

    if (
        request["model"] not in (MODEL, ftw.MODEL)
        or request["scene"].get("modality", "audio") != "audio"
    ):
        raise ValueError("Expected a YuE2 audio sampling request")
    scene, opts = request["scene"], dict(request.get("options") or {})
    is_ftw = request["model"] == ftw.MODEL
    if set(opts) - {
        "cache_dir",
        "revision",
        "vae_revision",
        "device",
        "memory_budget_gib",
        "ffmpeg",
    }:
        raise ValueError("Unexpected YuE2 runtime option")
    if is_ftw:
        ftw.staged_model(opts)
        opts["revision"] = ftw.REVISION
    out = Path(request["output"])
    strength = float(request["strength"])
    seconds = float(scene.get("duration_sec") or 10)
    if (
        out.suffix.lower() != ".mp3"
        or not math.isfinite(strength)
        or not math.isfinite(seconds)
        or seconds <= 0
    ):
        raise ValueError(
            "Expected an MP3 output, finite strength and positive duration"
        )
    if scene.get("negative_prompt"):
        raise ValueError("YuE2's audio request supports style and lyrics only")
    style = sound_only(scene["prompt"])
    lyrics = sound_only(scene.get("lyrics") or "[Instrumental]")
    adapter = Path(request["adapter"]) if request.get("adapter") else None
    union = adapter is not None and is_union(adapter)
    if union:
        with open_union(adapter, model=request["model"]) as leaves:
            raw = is_raw(leaves[0][0])
    else:
        raw = adapter is not None and is_raw(adapter)
    if raw:
        if is_ftw or opts.get("revision") != MODEL_REVISION:
            raise ValueError("A YuE2 RAW render requires its exact model revision")
    if configure_raw_worker and (raw or request.get("strict_music_vibe") is True):
        _configure_raw_worker()

    device = opts.get("device", "cuda:0")
    with ExitStack() as stack:
        pipe = stack.enter_context(
            YuE2Pipeline.from_pretrained(
                ftw.MODEL_ID if is_ftw else MODEL_ID,
                vae=VAE_ID,
                revision=opts.get("revision"),
                vae_revision=opts.get("vae_revision"),
                cache_dir=opts.get("cache_dir"),
                device=device,
                local_files_only=True,
                backend="torch-eager",
                quantization="none",
                offload_ar=False,
                memory_budget_gib=opts.get("memory_budget_gib", 16),
            )
        )

        if is_ftw and pipe.weights["mot"] != ftw.MODEL_IDENTITY:
            raise ValueError("Loaded FTW weights differ from the pinned snapshot")

        song = SongRequest(
            style=style, lyrics=lyrics, seed=int(scene["seed"]), cot="off"
        )
        # YuE2 uses 25 latent frames/s, with one frame for each semantic token.
        tokens = max(1, math.ceil(seconds * 25))
        semantic, latents = _synthesize(
            pipe, song, tokens=tokens, strength=strength, adapter=adapter, raw=raw,
            union=union, is_ftw=is_ftw, opts=opts, device=device,
        )
        release_for_decode(pipe)
        audio = pipe.decode(latents)
        with TemporaryDirectory(dir=out.parent) as scratch:
            wav = Path(scratch) / "sample.wav"
            sf.write(wav, audio[: max(1, round(seconds * 48000))], 48000)
            mp3 = Path(scratch) / "sample.mp3"
            subprocess.run(
                [
                    encoder(opts),
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(wav),
                    "-codec:a",
                    "libmp3lame",
                    "-q:a",
                    "2",
                    str(mp3),
                ],
                check=True,
            )
            mp3.replace(out)
    receipt = {"output": str(out), "nsfw_level": scene.get("nsfw_level", "safe")}
    if request.get("semantic_history") is True:
        from yue2.protocol import CODEC_OFFSET
        # SemanticResult uses codec-relative IDs. The AR prefix takes vocabulary IDs.
        receipt["semantic_history"] = [int(token) + CODEC_OFFSET for token in semantic.tokens[:24]]
    return receipt


def main():
    request = json.load(sys.stdin)
    sys.stdout.flush()
    fd = os.dup(1)
    try:
        os.dup2(2, 1)
        with redirect_stdout(sys.stderr):
            if sys.argv[1:] == ["--check"]:
                receipt = check(request)
            elif not sys.argv[1:]:
                receipt = sample(request, configure_raw_worker=True)
            else:
                raise ValueError("Usage: yue2-merge-sample [--check]")
    finally:
        os.dup2(fd, 1)
        os.close(fd)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
