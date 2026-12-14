"""Regenerate the current YuE2 lock from the reviewed Git or wheel installation."""
from importlib.metadata import distribution
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
CORE_COMMIT = '9e3a89867cf98109c0cc8e8ef7800449697bfdd9'


def lock_runtime(destination):
    installed = distribution('particle-sliders-core')
    origin = json.loads(installed.read_text('direct_url.json') or '{}')
    value = json.loads(destination.read_text())
    vcs = origin.get('vcs_info', {})
    wheel = origin.get('archive_info', {}).get('hashes', {}).get('sha256')
    pinned_vcs = (vcs.get('vcs') == 'git' and vcs.get('commit_id') == CORE_COMMIT
                  and origin.get('url') == 'https://github.com/HyperGAN/particle-sliders.git'
                  and origin.get('subdirectory') == 'packages/particle-sliders-core')
    pinned_wheel = bool(wheel and wheel == value['core']['wheel_sha256'])
    if installed.version != '0.18.1' or not (pinned_vcs or pinned_wheel):
        raise ValueError('install the exact reviewed Particle Sliders core source')
    value['core'].update(commit=CORE_COMMIT, version=installed.version)
    release = json.loads(installed.locate_file('particle_sliders/engine_release.json').read_text())
    if release['version'] != '0.18.1':
        raise ValueError('core must use the published ParticleGAN 0.18.1 release')
    files = (str(path) for path in installed.files or ())
    sources = {name: hashlib.sha256(installed.locate_file(name).read_bytes()).hexdigest()
               for name in files
               if name.startswith(('particle_sliders/', 'concept_slider_core/'))
               and '__pycache__' not in Path(name).parts and not name.endswith('.pyc')}
    value['source_sha256'] = sources
    value['particlegan'] = dict(
        version=release['version'], release_commit=release['source_commit'],
        profiles={release['source_profile']: dict(
            version=release['version'], commit=release['source_commit'],
            wheel_sha256=release['wheel_sha256'],
            source_sha256=hashlib.sha256(json.dumps(
                release['python_sources'], sort_keys=True, allow_nan=False).encode()).hexdigest())})
    destination.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    lock_runtime(ROOT / 'yue2_sliders/lifecycle-runtime.lock.json')
