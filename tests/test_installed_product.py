"""Run outside the checkout against an installed product wheel; CPU only."""
import hashlib
from importlib import metadata
import json
from pathlib import Path

import pytest

import yue2_sliders
_distribution = metadata.distribution('yue2-particle-sliders')
if (Path(yue2_sliders.__file__).resolve().parent != Path(_distribution.locate_file('yue2_sliders')).resolve()
        or not Path(_distribution.locate_file('yue2_sliders/_assets')).is_dir()):
    pytest.skip('run outside the checkout against the installed product wheel', allow_module_level=True)


def test_installed_data_and_entrypoints_use_the_current_cohort():
    from yue2_sliders.resources import CONFIGS
    from yue2_sliders.response_runtime import CORE_PIN, LOCK, verify_runtime
    from yue2_sliders.samples import catalog_controls, featured_links, load_sample_cards

    distribution = metadata.distribution('yue2-particle-sliders')
    package = Path(distribution.locate_file('yue2_sliders')).resolve()
    assert CONFIGS == package / '_assets'  # No repository data fallback in a wheel.
    assert len(catalog_controls()) == 16
    assert len(featured_links(load_sample_cards())) == 3
    lock = json.loads(LOCK.read_text())
    assert lock['core']['commit'] == CORE_PIN
    requirement = next(r for r in distribution.requires if r.startswith('particle-sliders-core'))
    assert '@' + CORE_PIN + '#subdirectory=packages/particle-sliders-core' in requirement
    assert verify_runtime()['core_commit'] == CORE_PIN
    registrations = {(ep.group, ep.name): ep for ep in distribution.entry_points}
    assert metadata.version('particlegan') == '0.18.0'
    assert 'particlegan==0.18.0' in [r.replace(' ', '') for r in distribution.requires]
    response = 'particle_sliders.response_backends'
    inference = 'particle_sliders.inference_backends'
    merge = 'particle_sliders.merge_backends'
    expected = {
        (response, 'yue2'): 'lifecycle:BACKEND',
        (response, 'yue2-joint2'): 'joint2:BACKEND',
        (response, 'yue2-anima-v2'): 'anima_v2:BACKEND',
        (response, 'yue2-ftw-4.6b'): 'ftw:BACKEND',
        (inference, 'yue2'): 'response_native:INFERENCE',
        (inference, 'yue2-joint2'): 'joint2:INFERENCE',
        (inference, 'yue2-anima-v2'): 'anima_v2:INFERENCE',
        (merge, 'yue2'): 'merge:merge',
        (merge, 'yue2-3b'): 'merge:merge',
        (merge, 'yue2-ftw-4.6b'): 'ftw:merge',
        ('console_scripts', 'yue2-vibe-train'): 'vibe:main',
        ('console_scripts', 'yue2-ftw-vibe-train'): 'ftw_vibe:main',
        ('console_scripts', 'yue2-merge-sample'): 'merge_sample:main',
    }
    assert len(distribution.entry_points) == len(expected)
    assert {key: ep.value for key, ep in registrations.items()} == {
        key: 'yue2_sliders.' + target for key, target in expected.items()
    }
    import importlib.util
    for archived_module in ('hndl_response', 'integration', 'train', 'infer'):
        assert importlib.util.find_spec(f'yue2_sliders.{archived_module}') is None
    assert not (package / 'hndl-runtime.lock.json').exists()
    assert not (package / 'hndl_audio_critic.hndl').exists()


def test_default_fresh_process_discovers_only_its_installed_backends(tmp_path):
    import subprocess
    import sys
    code = '''
import importlib.abc, sys
from importlib import metadata
assert metadata.version('particle-sliders-core') == '0.18.0'
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        # Core 0.18 uses HyperGAN components. The separate HNDL profile stays isolated.
        if fullname in {'yue2_sliders.hndl_response', 'particle_sliders.fibo_hndl', 'hndl'}:
            raise AssertionError('default discovered HNDL dependency: ' + fullname)
sys.meta_path.insert(0, Guard())
distribution = metadata.distribution('yue2-particle-sliders')
for entry in distribution.entry_points:
    target = entry.load()
    if entry.group in ('particle_sliders.response_backends', 'particle_sliders.inference_backends'):
        assert target.name == entry.name
    else:
        assert callable(target)
for group in ('particle_sliders.response_backends', 'particle_sliders.inference_backends'):
    assert not list(metadata.entry_points(group=group, name='yue2-hndl'))
assert 'hndl' not in sys.modules
print('default installed discovery passed without optional HNDL imports')
'''
    result = subprocess.run([sys.executable, '-I', '-c', code], cwd=tmp_path,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_streaming_file_digest_remains_available_without_hashlib_helper(tmp_path, monkeypatch):
    from yue2_sliders.backend import file_digest
    monkeypatch.delattr(hashlib, 'file_digest', raising=False)
    data = b'YuE2 provenance\x00' * 100000  # Cross the streaming chunk boundary.
    path = tmp_path / 'model-fragment'
    path.write_bytes(data)
    assert file_digest(path) == hashlib.sha256(data).hexdigest()


def test_new_shared_version_is_rejected_without_touching_the_lock(monkeypatch):
    from yue2_sliders import response_runtime as runtime
    lock = runtime.LOCK.read_bytes()
    original = runtime.metadata.distribution

    class NewCore:
        version = '0.14.0'
        def read_text(self, name):
            return '{}'

    monkeypatch.setattr(runtime.metadata, 'distribution', lambda name:
                        NewCore() if name == 'particle-sliders-core' else original(name))
    with pytest.raises(ValueError, match='core version differs'):
        runtime.verify_runtime()
    assert runtime.LOCK.read_bytes() == lock
