"""Bind the single-brief music workflow to FTW's 38-layer AR and native decoder."""

from pathlib import Path

from . import ftw
from .vibe import VAE_ID, VAE_REVISION, assets, teacher_rows


def host(options, *, check=False):
    from particle_sliders_vibe import digest, file_digest
    from particle_sliders_vibe.music_native import NativeMusicHost, check_native_sampler
    from yue2.storage import resolve_model
    from .merge_sample import _configure_raw_worker

    options = dict(options)
    if options.pop("formulation", ftw.FORMULATION) != ftw.FORMULATION:
        raise ValueError("FTW Vibe training requires the current joint2 profile")
    if set(options) - {"cache_dir", "device", "revision", "vae_revision", "memory_budget_gib", "ffmpeg"}:
        raise ValueError("Unknown FTW Vibe runtime option")
    if (options.get("revision", ftw.REVISION) != ftw.REVISION
            or options.get("vae_revision", VAE_REVISION) != VAE_REVISION):
        raise ValueError("FTW Vibe requires the pinned 4.6B and VAE revisions")
    cache = str(Path(options["cache_dir"]).resolve(strict=True))
    device = options.get("device", "cuda:0")
    sample = dict(options, cache_dir=cache, device=device, revision=ftw.REVISION, vae_revision=VAE_REVISION)
    fit = dict(cache_dir=cache, device=device, revision=ftw.REVISION, base_precision="bfloat16",
               formulation=ftw.FORMULATION, pg_source_profile=ftw.PG_SOURCE_PROFILE,
               penalty_input_domain=ftw.DOMAIN, batch=ftw.fixed_settings()["batch_size"])
    if check:
        check_native_sampler("yue2_sliders.merge_sample", ftw.MODEL, sample)
    vae = Path(resolve_model(VAE_ID, revision=VAE_REVISION, cache_dir=cache, local_files_only=True))
    identity = dict(revision=ftw.REVISION, base=ftw.MODEL_IDENTITY, vae_revision=VAE_REVISION,
                    vae_sha256=digest(assets.sources(vae)), tokenizer_sha256=ftw.TOKENIZER_SHA256,
                    sampler_sha256=file_digest(Path(__file__).with_name("merge_sample.py")),
                    response="native_shared_semantic_history")
    return NativeMusicHost(ftw.MODEL, ftw.MODEL, "yue2_sliders.merge_sample", sample,
                           fit, identity, _configure_raw_worker, teacher_rows, history=True,
                           open_fit=ftw.BACKEND.open, export=ftw.write_candidate)


def main():
    from particle_sliders_vibe.music_cli import product_main
    return product_main(ftw.MODEL)


if __name__ == "__main__":
    main()
