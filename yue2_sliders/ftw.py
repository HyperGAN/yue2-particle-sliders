"""FTW 4.6B native YuE2 score-tower sliders using the shared joint critic.

Fresh fits train the current stamp, ``particle-joint2-r16-v1`` from
``winning_formulation()``. Archived ``particle-joint-1600-v1`` (soft-min)
adapters still load with ``joint_softmin_formulation()``.
"""

import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
from particle_sliders import joint_softmin_formulation, winning_formulation
from particle_sliders.audio import audio_conditions
from particle_sliders.engine import (
    PG_SOURCE_PROFILE,
    PG_VERSION,
    ConditionalParticleGAN,
    _validate_module,
)
from particle_sliders.lifecycle import Binding
from particle_sliders.response import ResponseBackend, ResponseCapabilities
from torch import nn

from .backend import YuE2Backend
from .native_assets import file_sha256
from .response_binding import YuE2ARResponseAdapter
from .response_native import NativeOwner, native_initialization_rng
from .response_provider import prepare_rows
from .slider import ParticleSlider

MODEL = "yue2-ftw-4.6b"
MODEL_ID = "goldhub/YuE2-RS-FTW-4.6B"
REVISION = "532edc584eb7d3f127980003462b28f07efb4791"
FORMULATION = "particle-joint2-r16-v1"
ARCHIVED_FORMULATION = "particle-joint-1600-v1"
FORMAT = "yue2-ftw-joint-raw-v1"
DOMAIN = "continuous"
REVIEWED_HISTORIES = True
WEIGHTS = {
    "bytes": 9274907648,
    "sha256": "c996d2905b2e7971e362a615dcdd152cf5cd51e19588f6658bca6068bd2079ae",
}
MODEL_IDENTITY = {
    "files": {"model.safetensors": WEIGHTS},
    "config_sha256": "8661be8f01a6b4a62de1cf14e6c29d322d1e58f916487041a74446d41955b716",
}
TOKENIZER_SHA256 = "b2b1b8dfb5cc5f024bafc373121c6aba3f66f9a5a0269e243470a1de16a33186"


def stamp():
    """The stamp fresh FTW fits train on."""
    result = winning_formulation()
    if result.formulation_id != FORMULATION or result.spec["critic"] != "joint2":
        raise ValueError("FTW requires the shared particle-joint2-r16-v1 formulation")
    return result


def archived_stamp():
    """The retired soft-min stamp that archived FTW adapters were trained on."""
    result = joint_softmin_formulation()
    if result.formulation_id != ARCHIVED_FORMULATION or result.spec["critic"] != "joint":
        raise ValueError("Archived FTW adapters require the particle-joint-1600-v1 soft-min stamp")
    return result


def stamp_for(formulation):
    if formulation == FORMULATION:
        return stamp()
    if formulation == ARCHIVED_FORMULATION:
        return archived_stamp()
    raise ValueError(f"Unknown FTW formulation {formulation!r}")


def staged_model(options):
    from yue2.storage import resolve_model

    if options.get("revision", REVISION) != REVISION:
        raise ValueError("FTW requires its pinned Hub revision")
    root = resolve_model(
        MODEL_ID,
        revision=REVISION,
        cache_dir=options.get("cache_dir"),
        local_files_only=True,
    )
    if (
        (root / "model.safetensors").stat().st_size != WEIGHTS["bytes"]
        or file_sha256(root / "config.json") != MODEL_IDENTITY["config_sha256"]
        or file_sha256(root / "qwen.tiktoken") != TOKENIZER_SHA256
    ):
        raise ValueError(
            "Local FTW model or tokenizer differs from the pinned snapshot"
        )
    return root


def fixed_settings():
    spec = stamp().spec
    return {
        "batch_size": 2,
        "grad_accum": 1,
        "learning_rate": spec["g_lr"],
        "generator_lr": spec["g_lr"],
        "critic_lr": spec["d_lr"],
        "prior_lr": spec["particle_lr"],
        "rank": spec["adapter_rank"],
        "alpha": spec["adapter_alpha"],
    }


class ResidualCritic(nn.Module):
    """Pass the stock engine's paired-error input to the shared winning critic."""

    def __init__(self, formulation, rows):
        super().__init__()
        self.joint = formulation.critic(
            torch.cat([row.target for row in rows]),
            neutrals=torch.cat([row.neutral for row in rows]),
        )

    def forward(self, residual, condition):
        return self.joint(residual)


class NormalizedResponse(YuE2ARResponseAdapter):
    def generated(self, prepared):
        return self.normalize(super().generated(prepared))


def check(options):
    from particle_sliders.joint2_audio import check_engine

    from .backend import require_yue2

    check_engine()
    stamp()
    require_yue2()
    device = torch.device(options.get("device", "cuda:0"))
    if (
        device.type != "cuda"
        or device.index is None
        or device.index >= torch.cuda.device_count()
        or torch.cuda.get_device_capability(device)[0] < 8
    ):
        raise ValueError("FTW training requires CUDA bfloat16")
    staged_model(options)


def build(options):
    formulation = stamp()
    settings = fixed_settings()
    seed = options.get("seed", 7)
    device = options.get("device", "cuda:0")
    backend = YuE2Backend(
        MODEL_ID, revision=REVISION, cache_dir=options.get("cache_dir"), device=device
    )
    if backend.identity != MODEL_IDENTITY:
        raise ValueError("Loaded FTW weights differ from the pinned snapshot")
    owner = NativeOwner(
        backend.model, slider_factory=lambda model: ParticleSlider(model, formulation)
    )
    try:
        with native_initialization_rng({"device": device, "base_seed": seed}):
            slider = owner.attach_slider(backend.model)
            native = NormalizedResponse(
                backend,
                slider,
                model_identity=backend.identity,
                pg_source_profile=PG_SOURCE_PROFILE,
                penalty_input_domain=DOMAIN,
            )
            owner.adapter = native
            rows = prepare_rows(native, {"rows": options["rows"], "seed": seed})
            critic = ResidualCritic(formulation, rows).to(device)
        native.normalize = critic.joint.normalize
        conditions = audio_conditions(rows)
        normalized = [
            replace(
                row,
                target=native.normalize(row.target),
                neutral=native.normalize(row.neutral),
            )
            for row in rows
        ]
        game = ConditionalParticleGAN(
            native,
            normalized,
            critic,
            conditions=conditions,
            particles=slider.particles,
            response_domain="continuous_vector",
            pg_source_profile=PG_SOURCE_PROFILE,
            penalty_input_domain=DOMAIN,
            preset="unified_v17",
            sigma=0.15,
            batch_size=settings["batch_size"],
            seed=seed,
            total_steps=options["steps"],
            recipe_overrides={
                "lr": settings["generator_lr"],
                "d_lr_mult": settings["critic_lr"] / settings["generator_lr"],
                "prior_lr_mult": settings["prior_lr"] / settings["generator_lr"],
            },
        )
        return Binding(game, owner.close)
    except BaseException:
        owner.close()
        raise


BACKEND = ResponseBackend(
    MODEL,
    ResponseCapabilities(
        "routed_particle_gan",
        "audio_ar_hidden",
        "native_final_ar_hidden",
        "continuous_vector",
        (1, 2048),
        PG_VERSION,
        PG_SOURCE_PROFILE,
        DOMAIN,
        base_precisions=("bfloat16",),
        operations=("train", "resume"),
    ),
    build,
    check,
)


def write_slider(run, path):
    from safetensors.torch import save_file

    game = run.game
    if game.completed_steps != game.recipe.total_steps:
        raise ValueError("Export requires a completed FTW fit")
    slider = game.backend.slider
    record = {
        "format": FORMAT,
        "model": MODEL,
        "revision": REVISION,
        "base": game.backend.model_identity,
        "formulation": FORMULATION,
        "targets": slider.target_names,
        "completed_steps": game.completed_steps,
        "pg_version": game.signature["pg_version"],
        "pg_sources_sha256": game.signature["pg_sources_sha256"],
    }
    temporary = Path(path).with_suffix(".pending")
    save_file(
        {key: value.detach().cpu() for key, value in slider.state_dict().items()},
        str(temporary),
        metadata={"audio_slider": json.dumps(record, sort_keys=True)},
    )
    temporary.replace(path)
    return record


def validate(path, model):
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as source:
        record = json.loads((source.metadata() or {}).get("audio_slider", "{}"))
    paths = [
        f"model.layers.{i}.self_attn.{name}"
        for i in range(38)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj")
    ]
    if (
        model != MODEL
        or record.get("model") != MODEL
        or record.get("format") != FORMAT
        or record.get("revision") != REVISION
        or record.get("base") != MODEL_IDENTITY
        or record.get("formulation") not in (FORMULATION, ARCHIVED_FORMULATION)
        or record.get("targets") != paths
        or record.get("pg_version") != PG_VERSION
        or type(record.get("completed_steps")) is not int
        or record["completed_steps"] < 1
    ):
        raise ValueError(
            "Expected a joint FTW adapter for the pinned 38-layer checkpoint"
        )
    return {
        key: record[key]
        for key in ("format", "model", "revision", "base", "formulation", "targets")
    }


def merge(request):
    from particle_slider_merging.union import write_union

    if request["model"] != MODEL:
        raise ValueError("Expected the FTW base model")
    return write_union(request, validate=validate)


@contextmanager
def release_rack(runtime, sources):
    from particle_slider_merging.projections import install_routed_union
    from particle_slider_merging.union import open_rack
    from safetensors.torch import load_file

    if runtime.identity != MODEL_IDENTITY:
        raise ValueError("FTW adapter requires its original base checkpoint")
    model = runtime.model
    with open_rack(sources, model=MODEL) as leaves:
        if not leaves:
            raise ValueError("Select at least one FTW adapter")
        formulations = {validate(path, MODEL)["formulation"] for path, _ in leaves}
        if len(formulations) != 1:
            raise ValueError("FTW adapters in one rack must share a formulation")
        formulation = stamp_for(formulations.pop())
        owner = NativeOwner(
            model, slider_factory=lambda host: ParticleSlider(host, formulation)
        )
        undo = None
        try:
            slider = owner.attach_slider(model)
            weights = [gain for _, gain in leaves]
            state = load_file(str(leaves[0][0]))
            _validate_module(slider, state)
            slider.load_state_dict(state, strict=True)
            if len(leaves) > 1:
                from particle_sliders.backends import AdapterParameters

                network = AdapterParameters(
                    list(slider.named_parameters()), slider.scaled
                )
                packets = [{"network": {}}]
                for path, _ in leaves[1:]:
                    state = load_file(str(path))
                    _validate_module(slider, state)
                    packets.append(
                        {
                            "network": {
                                f"weights.{i}": state[name]
                                for i, name in enumerate(network.names)
                            }
                        }
                    )
                undo = install_routed_union(
                    SimpleNamespace(binding=SimpleNamespace(network=network)),
                    packets,
                    weights,
                )
                yield slider.scaled
            else:
                yield lambda gain: slider.scaled(gain * weights[0])
        finally:
            try:
                if undo is not None:
                    undo()
            finally:
                owner.close()
