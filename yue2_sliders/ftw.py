"""FTW 4.6B score-tower training and playback with native YuE2 conditioning."""

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
from particle_sliders import joint2, joint2_audio, joint_softmin_formulation, winning_formulation
from particle_sliders.engine import _validate_module
from particle_sliders.joint2_game import Joint2Game
from particle_sliders.lifecycle import Binding
from particle_sliders.response import ResponseBackend, ResponseCapabilities
from torch import nn

from .backend import YuE2Backend, attention_targets
from .native_assets import file_sha256
from .response_binding import YuE2ARResponseAdapter
from .response_native import NativeOwner, native_initialization_rng
from .response_provider import prepare_rows
from .slider import ParticleSlider

MODEL = "yue2-ftw-4.6b"
MODEL_ID = "goldhub/YuE2-RS-FTW-4.6B"
REVISION = "532edc584eb7d3f127980003462b28f07efb4791"
FORMULATION = joint2.PROFILE
ARCHIVED_FORMULATION = "particle-joint-1600-v1"
FORMAT = "yue2-ftw-joint2-shared-net-raw-v1"
ROUTED_FORMAT = "yue2-ftw-joint-raw-v1"
PG_SOURCE_PROFILE = joint2.PG_SOURCE_PROFILE
PG_VERSION = joint2.PG_VERSION
DOMAIN = joint2_audio.DOMAIN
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


class FieldComparator(nn.Module):
    """Expose the FTW final hidden vector as equal-width response positions."""

    def __init__(self, position_width):
        super().__init__()
        self.position_width = position_width
        self.joint = joint2.JointComparatorCritic(position_width, channel_axis=-1)

    def forward(self, residual, condition):
        return self.joint(residual.unflatten(-1, (-1, self.position_width)), condition)


def check(options):
    from .backend import require_yue2

    joint2_audio.check_engine()
    if options.get("formulation", FORMULATION) != FORMULATION:
        raise ValueError("Archived FTW training requires its recorded runtime")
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
    if options.get("formulation", FORMULATION) != FORMULATION:
        raise ValueError("Archived FTW training requires its recorded runtime")
    joint2_audio.check_engine()
    settings = fixed_settings()
    seed = options.get("seed", 7)
    device = options.get("device", "cuda:0")
    backend = YuE2Backend(
        MODEL_ID, revision=REVISION, cache_dir=options.get("cache_dir"), device=device
    )
    if backend.identity != MODEL_IDENTITY:
        raise ValueError("Loaded FTW weights differ from the pinned snapshot")
    with native_initialization_rng({"device": device, "base_seed": seed}):
        slider = joint2_audio.AudioSlider(attention_targets(backend.model))
        native, close = joint2_audio.attach_response(
            slider, YuE2ARResponseAdapter, backend, backend.identity
        )
    try:
        with native_initialization_rng({"device": device, "base_seed": seed}):
            rows = prepare_rows(native, {"rows": options["rows"], "seed": seed})
            critic = FieldComparator(stamp().spec["critic_position_dim"]).to(device)
        bank = joint2_audio.PairedBank(rows)
        if bank.response_shape[-1] % critic.position_width:
            raise ValueError("FTW hidden width must split into complete critic positions")
        initialization = joint2.initialize_fresh(
            slider, critic.joint, seed=seed, cohort_id=MODEL,
            source_identity=backend.identity, particles=slider.particles,
        )
        game = Joint2Game(
            native,
            bank,
            critic,
            particles=slider.particles,
            response_domain="continuous_vector",
            pg_source_profile=PG_SOURCE_PROFILE,
            penalty_input_domain=DOMAIN,
            batch_size=settings["batch_size"],
            seed=seed,
            total_steps=options["steps"],
            recipe_overrides={
                "lr": settings["generator_lr"],
                "d_lr_mult": settings["critic_lr"] / settings["generator_lr"],
                "prior_lr_mult": settings["prior_lr"] / settings["generator_lr"],
            },
        )
        game.initialization_receipt = initialization
        return Binding(game, close)
    except BaseException:
        close()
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
    if run.game.completed_steps != run.game.recipe.total_steps:
        raise ValueError("Export requires a completed FTW fit")
    return write_candidate(run, path)


def write_candidate(run, path):
    """Write a native FTW checkpoint for internal Vibe comparisons."""
    from safetensors.torch import save_file

    game = run.game
    if not 0 < game.completed_steps <= game.recipe.total_steps:
        raise ValueError("Expected an FTW checkpoint within the training budget")
    slider = game.backend.slider
    if not isinstance(game, Joint2Game) or not isinstance(slider, joint2_audio.AudioSlider):
        raise ValueError("FTW joint2 export requires the shared-net training game")
    record = {
        "format": FORMAT,
        "model": MODEL,
        "revision": REVISION,
        "base": game.backend.model_identity,
        "formulation": FORMULATION,
        "geometry": game.signature["formulation"],
        "targets": slider.targets,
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
        or (record.get("format"), record.get("formulation")) not in (
            (FORMAT, FORMULATION),
            (ROUTED_FORMAT, FORMULATION),
            (ROUTED_FORMAT, ARCHIVED_FORMULATION),
        )
        or record.get("pg_version") not in joint2.PG_RAW_VERSIONS
        or (record.get("format") == FORMAT
            and record.get("geometry") != joint2.geometry(pg_version=record["pg_version"]))
        or record.get("revision") != REVISION
        or record.get("base") != MODEL_IDENTITY
        or record.get("targets") != paths
        or type(record.get("completed_steps")) is not int
        or record["completed_steps"] < 1
    ):
        raise ValueError(
            "Expected a joint FTW adapter for the pinned 38-layer checkpoint"
        )
    return {
        key: record[key]
        for key in ("format", "model", "revision", "base", "formulation", "targets", "pg_version")
    }


def merge(request):
    from particle_slider_merging.union import write_union

    if request["model"] != MODEL:
        raise ValueError("Expected the FTW base model")
    return write_union(request, validate=validate)


@contextmanager
def load_shared_slider(runtime, path):
    from safetensors.torch import load_file

    if runtime.identity != MODEL_IDENTITY or validate(path, MODEL)["format"] != FORMAT:
        raise ValueError("Expected a shared-net FTW RAW for its original base checkpoint")
    targets = attention_targets(runtime.model)
    flags = {p: p.requires_grad for module in targets.values() for p in module.parameters()}
    slider = None
    try:
        for parameter in flags:
            parameter.requires_grad_(False)
        slider = joint2_audio.AudioSlider(targets)
        state = load_file(str(path))
        _validate_module(slider, state)
        slider.load_state_dict(state, strict=True)
        yield slider
    finally:
        if slider is not None:
            slider.close()
        for parameter, flag in flags.items():
            parameter.requires_grad_(flag)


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
        records = [validate(path, MODEL) for path, _ in leaves]
        cohorts = {(r["format"], r["formulation"], r["pg_version"]) for r in records}
        if len(cohorts) != 1:
            raise ValueError("FTW adapters in one rack must share a format, formulation and ParticleGAN release")
        format_name, formulation_name, _ = cohorts.pop()
        if format_name == FORMAT:
            from .merge import calibrated
            with joint2_audio.studio_rack(calibrated(leaves), lambda path: load_shared_slider(runtime, path)) as scaled:
                yield scaled
            return
        formulation = stamp_for(formulation_name)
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
