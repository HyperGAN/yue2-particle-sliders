"""Bind music vibe training to YuE2's matched AR paths and native decoder."""

from functools import partial
from pathlib import Path

from . import native_assets as assets
from .defaults import VAE_ID
from .merge import MODEL

VAE_REVISION = "9a94e1d0ea9f8087e98f77fa88df4a4068104d2a"


def teacher_rows(selected):
    rows = []
    for row in selected:
        case, winner = row["case"], row["winner"]
        base = dict(neutral=case["neutral"], positive=winner["caption"], lyrics=case["lyrics"])
        histories = {}
        for clip in (row["neutral"], winner["positive"]):
            history = clip["semantic"]
            if not isinstance(history, list) or len(history) < 24:
                raise ValueError("Selected YuE2 waveform is missing its native semantic history")
            for position in (4, 24):
                shared = tuple(history[:position])
                histories[shared] = dict(base, history_ids=list(shared))
        rows.extend(histories.values())
    return rows


def host(options, *, check=False):
    from particle_sliders_vibe import digest, file_digest
    from particle_sliders_vibe.music_native import NativeMusicHost, check_native_sampler, write_candidate
    from yue2.storage import resolve_model
    from .merge_sample import _configure_raw_worker
    from .response_runtime import verify_runtime

    from particle_sliders import anima_v2, joint2

    # Fresh fits train the joint2 winner; the archived cycle28 profile stays selectable.
    profile = options.get("formulation", joint2.PROFILE)
    backends = {joint2.PROFILE: "yue2-joint2", anima_v2.PROFILE: "yue2-anima-v2"}
    if profile is not None and profile not in backends:
        raise ValueError("Unknown native audio formulation")
    rates = {"lr", "d_lr_mult", "prior_lr_mult", "preset"}
    if set(options) - {"cache_dir", "device", "revision", "vae_revision", "memory_budget_gib", "ffmpeg"} - rates - {"formulation"}:
        raise ValueError("Unknown YuE2 vibe runtime option")
    if (options.get("revision", assets.MODEL_REVISION) != assets.MODEL_REVISION
            or options.get("vae_revision", VAE_REVISION) != VAE_REVISION):
        raise ValueError("YuE2 music vibe requires the pinned generator and VAE revisions")
    cache = str(Path(options["cache_dir"]).resolve(strict=True))
    device = options.get("device", "cuda:0")
    sample = dict(cache_dir=cache, device=device, revision=assets.MODEL_REVISION, vae_revision=VAE_REVISION,
                  **{key: options[key] for key in ("memory_budget_gib", "ffmpeg") if key in options})
    fit = dict(cache_dir=cache, device=device, revision=assets.MODEL_REVISION, base_precision="bfloat16",
               native_numerical_profile=assets.NUMERICAL_PROFILE, pg_source_profile=assets.PROFILE,
               penalty_input_domain="continuous", **{key: options[key] for key in rates if key in options})
    if profile:
        from particle_sliders import anima_v2_audio, joint2_audio
        audio = joint2_audio if profile == joint2.PROFILE else anima_v2_audio
        fit.pop("native_numerical_profile")
        fit.update(formulation=profile, pg_source_profile=audio.SOURCE)
        audio.validate(fit)
    if check:
        _configure_raw_worker()
        if profile is None:
            verify_runtime(fit)
            assets.verify_native(fit)
        check_native_sampler("yue2_sliders.merge_sample", MODEL, sample)
    vae = Path(resolve_model(VAE_ID, revision=VAE_REVISION, cache_dir=cache, local_files_only=True))
    identity = dict(revision=assets.MODEL_REVISION, profile=profile or assets.NUMERICAL_PROFILE,
                    asset_lock_sha256=file_digest(assets.LOCK), vae_revision=VAE_REVISION,
                    vae_sha256=digest(assets.sources(vae)),
                    sampler_sha256=file_digest(Path(__file__).with_name("merge_sample.py")),
                    response="native_shared_semantic_history")
    native = {}
    if profile == joint2.PROFILE:
        from .joint2 import BACKEND
        native = dict(open_fit=BACKEND.open, export=partial(write_candidate, model=MODEL))
    return NativeMusicHost(MODEL, backends[profile] if profile else "yue2", "yue2_sliders.merge_sample", sample, fit, identity,
                           _configure_raw_worker, teacher_rows, history=True, **native)



def main():
    from particle_sliders_vibe.music_cli import product_main
    return product_main(MODEL)


if __name__ == "__main__":
    main()
