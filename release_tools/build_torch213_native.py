"""Build the YuE2 compatibility wheel with the reviewed upstream source bytes."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

LOCK = Path(__file__).resolve().parents[1] / "yue2_sliders" / "native-assets.lock.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "upstream", type=Path, help="Git checkout of the YuE2 upstream source"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads(LOCK.read_text())
    versions = lock["runtime_versions"]
    wheel_version = versions["yue2-infer"]
    output = args.out.resolve()
    with TemporaryDirectory() as temp:
        work = Path(temp)
        source = work / "source"
        source.mkdir()
        archive_path = work / "upstream.tar"
        with archive_path.open("wb") as archive:
            subprocess.run(
                ["git", "-C", str(args.upstream), "archive", lock["upstream_commit"]],
                stdout=archive,
                check=True,
            )
        with tarfile.open(archive_path) as archive:
            archive.extractall(source, filter="data")
        package = source / "src" / "yue2"
        sources = {
            str(path.relative_to(package)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in package.rglob("*")
            if path.is_file()
        }
        if sources != lock["upstream_sources_sha256"]:
            raise ValueError("YuE2 source bytes differ from the release inventory")
        config = source / "pyproject.toml"
        metadata = config.read_text()
        pin = f'version = "{wheel_version.split("+", 1)[0]}"'
        if metadata.count(pin) != 1:
            raise ValueError("Unexpected upstream wheel version")
        # HyperGAN components require safetensors >=0.8. Only the compatibility
        # wheel's dependency metadata changes. The source inventory above stays exact.
        for dependency in ("torch", "safetensors"):
            metadata, count = re.subn(
                rf'"{dependency}==[^"]+"', f'"{dependency}=={versions[dependency]}"', metadata
            )
            if count != 1:
                raise ValueError(f"Expected the upstream {dependency} requirement")
        config.write_text(metadata.replace(pin, f'version = "{wheel_version}"'))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "build",
                "--wheel",
                "--no-isolation",
                "--outdir",
                str(output),
            ],
            cwd=source,
            check=True,
        )


if __name__ == "__main__":
    main()
