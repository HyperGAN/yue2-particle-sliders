"""Merge YuE2's native AR response packets and published routed-particle weights."""

import json
import math
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .backend import architecture_of, attention_targets
from .defaults import MODEL_ID, PROJECTIONS, UPSTREAM_REVISION
from .stamp import locked_stamp

MODEL = "yue2-3b"
BACKENDS = ("yue2",)
RELEASE_FORMATS = {
    "yue2-particle-sliders-routed-ar-v1",
    "conceptmod-yue2-routed-particle-ar-v1",
}


def is_raw(path):
    with Path(path).open("rb") as stream:
        return (
            stream.read(2) == b"PK"
        )  # Modern torch.save ZIP. read_inference validates the packet.


def calibrated(leaves):
    """Apply each source's listening dose once, preserving signed merge weights."""
    from particle_sliders.calibration import read_calibration, read_record

    result = []
    release = None
    for path, weight in leaves:
        _, record = read_record(path, "audio_slider")
        version = record.get("pg_version")
        if not version or (release is not None and release != version):
            raise ValueError("Audio adapters in one rack must share a ParticleGAN release")
        release = version
        result.append((path, read_calibration(record, warn=False).dose(weight)))
    return result


def is_cycle28(path):
    """True for a paired audio RAW: the current joint2 format or an archived cycle28 one."""
    if is_raw(path):
        return False
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return "audio_slider" in (f.metadata() or {})


def paired_profile(path):
    """(core audio module, YuE2 host module) that own a paired audio RAW, chosen by its recorded format."""
    from particle_sliders import anima_v2_audio, joint2_audio
    with safe_open(str(path), framework="pt", device="cpu") as f:
        fmt = json.loads((f.metadata() or {})["audio_slider"]).get("format")
    if fmt == joint2_audio.FORMAT:
        from . import joint2 as host
        return joint2_audio, host
    if fmt == anima_v2_audio.FORMAT:
        from . import anima_v2 as host
        return anima_v2_audio, host
    raise ValueError("Unsupported YuE2 paired audio RAW format")


def open_paired(path, model, identity):
    return paired_profile(path)[1].open_slider(path, model, identity)


def _release(path):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        record = json.loads(
            metadata.get("yue2_particle_sliders") or metadata.get("conceptmod") or "{}"
        )
        if (
            record.get("format") not in RELEASE_FORMATS
            or record.get("model_id") != MODEL_ID
            or record.get("upstream_revision") != UPSTREAM_REVISION
        ):
            raise ValueError("Expected native YuE2 routed AR release weights")
        stamp, _ = locked_stamp()
        for key, name in (
            ("rank", "adapter_rank"),
            ("alpha", "adapter_alpha"),
            ("particles", "parts"),
            ("particle_dim", "particle_dim"),
        ):
            if record.get(key) != stamp.spec[name]:
                raise ValueError(f"Incompatible YuE2 release {key}")
        arch = record["architecture"]
        count = arch["num_hidden_layers"]
        if type(count) is not int or not 1 <= count <= 128:
            raise ValueError("Invalid YuE2 layer count")
        paths = [
            f"model.layers.{i}.self_attn.{n}" for i in range(count) for n in PROJECTIONS
        ]
        if paths != record.get("targets"):
            raise ValueError("YuE2 target set/order differs from AR attention")
        h, rank = arch["hidden_size"], stamp.spec["adapter_rank"]
        q, kv = (
            arch["num_attention_heads"] * arch["head_dim"],
            arch["num_key_value_heads"] * arch["head_dim"],
        )
        if record.get("dummy"):
            kv = h
        shapes = {"particles": (record["particles"], record["particle_dim"])}
        with torch.random.fork_rng(devices=[]):
            bridge = stamp.bridge().state_dict()
        for path_name in paths:
            prefix = "adapters." + path_name.replace(".", "-")
            which = path_name.rsplit(".", 1)[-1]
            inputs = q if which == "o_proj" else h
            outputs = (
                kv if which in ("k_proj", "v_proj") else (h if which == "o_proj" else q)
            )
            shapes[prefix + ".lora_down.weight"] = (rank, inputs)
            shapes[prefix + ".lora_up.weight"] = (outputs, rank)
            shapes[prefix + ".alpha"] = ()
            shapes.update(
                {prefix + ".bridge." + k: tuple(t.shape) for k, t in bridge.items()}
            )
        if set(shapes) != set(f.keys()):
            raise ValueError("Incomplete YuE2 routed checkpoint")
        for name, shape in shapes.items():
            tensor = f.get_tensor(name)
            if (
                tuple(tensor.shape) != shape
                or not tensor.is_floating_point()
                or not torch.isfinite(tensor).all()
            ):
                raise ValueError(f"Invalid YuE2 release tensor {name}")
            if name.endswith(".alpha") and float(tensor) != record["alpha"]:
                raise ValueError("YuE2 projection alpha differs from the release")
    if not record.get("dummy") and not record.get("model_identity"):
        raise ValueError("Published YuE2 weights must identify the frozen model")
    return {
        k: record.get(k)
        for k in (
            "model_id",
            "model_identity",
            "architecture",
            "upstream_revision",
            "dummy",
        )
    }


def raw_cohort(packet):
    """Compare exact loaded model weights while preserving each source's training seed."""
    spec = packet["specification"]
    identity = spec["identity"]
    model = identity["model"]
    config = spec["configuration"]
    if (
        not isinstance(model.get("frozen_base_sha256"), str)
        or len(model["frozen_base_sha256"]) != 64
        or model.get("base_seed") != config.get("base_seed")
    ):
        raise ValueError(
            "YuE2 RAW must identify its frozen model and consistent source seed"
        )
    return {
        **spec,
        "configuration": {k: v for k, v in config.items() if k != "base_seed"},
        "identity": {
            **identity,
            "model": {k: v for k, v in model.items() if k != "base_seed"},
        },
    }


def validate(path, model):
    if model != MODEL:
        raise ValueError("Expected the YuE2 3B family")
    if is_raw(path):
        from particle_slider_merging.native import raw_identity

        return raw_identity(path, BACKENDS, identity=raw_cohort)
    if is_cycle28(path):
        record = paired_profile(path)[0].read_record(path)
        return {key: record[key] for key in ("format", "base", "model", "targets", "formulation", "pg_version")}
    return _release(path)


def merge(request):
    from particle_slider_merging.union import write_union

    if request["model"] not in (MODEL, "yue2"):
        raise ValueError("Expected the YuE2 3B family")
    return write_union({**request, "model": MODEL}, validate=validate)


@contextmanager
def release_rack(runtime, sources):
    """Attach to an existing AR host and restore its owned forwards on exit."""
    from particle_slider_merging.projections import install_routed_union
    from particle_slider_merging.union import open_rack

    from .slider import ParticleSlider, RoutedProjection

    model = runtime.model
    with open_rack(sources, model=MODEL) as leaves:
        if not leaves:
            raise ValueError("Select at least one YuE2 adapter")
        if is_cycle28(leaves[0][0]):
            from particle_sliders.joint2_audio import studio_rack
            with studio_rack(calibrated(leaves), lambda path: open_paired(path, model, runtime.identity)) as scaled:
                yield scaled
            return
        records = [_release(path) for path, _ in leaves]
        first = records[0]
        if any(r != first for r in records):
            raise ValueError("YuE2 source model cohorts differ")
        if (
            architecture_of(model) != first["architecture"]
            or bool(runtime.dummy) != bool(first["dummy"])
            or first["model_identity"] is not None
            and runtime.identity != first["model_identity"]
        ):
            raise ValueError(
                "YuE2 slider was trained on different base weights or architecture"
            )
        hosts = list(attention_targets(model).values())
        if any("forward" in vars(host) for host in hosts):
            raise ValueError("YuE2 AR host already has an installed projection")
        original = [(host, host.forward) for host in hosts]
        gradients = [(p, p.requires_grad) for p in model.parameters()]
        undo = None
        try:
            device = next(model.parameters()).device
            with torch.random.fork_rng(
                devices=[device.index] if device.type == "cuda" else []
            ):
                slider = ParticleSlider(model, locked_stamp()[0])
            state = load_file(str(leaves[0][0]))
            slider.load_state_dict(state, strict=True)
            named = dict(slider.named_parameters())
            network = SimpleNamespace(
                weights=tuple(named.values()),
                names=tuple(named),
                particles=slider.particles,
                _scale_context=slider.scaled,
            )
            weights = [weight for _, weight in leaves]
            if len(leaves) > 1:
                packets = [{"network": {}}]
                for path, _ in leaves[1:]:
                    state = load_file(str(path))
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
                with_scale = slider.scaled
            else:

                def with_scale(control):
                    return slider.scaled(weights[0] * control)

            yield with_scale
        finally:
            if undo:
                undo()
            for host, previous in original:
                current = vars(host).get("forward")
                installed = getattr(current, "__self__", None)
                if (
                    isinstance(installed, RoutedProjection)
                    and installed.org_forward == previous
                ):
                    del host.forward
                elif current is not None:
                    raise RuntimeError(
                        "YuE2 host projection ownership changed during the merge"
                    )
            for parameter, gradient in gradients:
                parameter.requires_grad_(gradient)


def open_merged(artifact, *, options=None, operation="response", **request):
    from particle_slider_merging.union import open_union

    with open_union(artifact, model=MODEL) as leaves:
        raw = is_raw(leaves[0][0])
    if raw:
        from particle_slider_merging.native import open_raw_union
        from particle_slider_merging.projections import install_routed_union

        return open_raw_union(
            artifact,
            model=MODEL,
            backend_names=BACKENDS,
            install=install_routed_union,
            options=options,
            operation=operation,
            identity=raw_cohort,
            **request,
        )
    if operation != "response":
        raise ValueError(
            "Use yue2-merge-sample to render the published YuE2 music adapters"
        )
    from particle_slider_merging.union import file_hash

    from .backend import YuE2Backend

    opts = dict(options or {})
    if set(opts) - {"device", "revision", "cache_dir", "dummy"}:
        raise ValueError("Unexpected YuE2 native response options")
    runtime = YuE2Backend(**opts, allow_hub=False)
    return _ReleaseSession(runtime, artifact, file_hash(artifact))


class _ReleaseSession:
    selection = "published"

    def __init__(self, runtime, artifact, digest):
        self.runtime = runtime
        self.manifest = {
            "sha256": digest,
            "origin": {"model": MODEL, "format": "published AR particle union"},
        }
        self._context = release_rack(runtime, [(artifact, 1.0)])
        self._scaled = self._context.__enter__()
        self.closed = False

    @torch.inference_mode()
    def response(self, *, token_ids, strength=1.0, seed=0):
        if self.closed or not math.isfinite(strength):
            raise ValueError("An open YuE2 session and finite strength are required")
        if not token_ids or any(
            type(t) is not int or not 0 <= t < self.runtime.model.config.vocab_size
            for t in token_ids
        ):
            raise ValueError("Expected in-vocabulary YuE2 token IDs")
        with self._scaled(strength):
            return self.runtime.hidden(list(token_ids))[:, -1].detach().clone()

    def close(self):
        if not self.closed:
            self._context.__exit__(None, None, None)
            self._scaled = None
            self.runtime = None
            self.closed = True

    def __enter__(self):
        if self.closed:
            raise RuntimeError("YuE2 merge session was closed")
        return self

    def __exit__(self, *args):
        self.close()


merge.open_inference = open_merged
