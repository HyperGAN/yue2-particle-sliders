# Train YuE2 3B and YuE2 FTW 4.6B from a vibe

Use the current response package and its Torch 2.13.0+cu126 compatibility
runtime. Install the product with the native, merge and vibe extras and
provide the pinned YuE2 compatibility wheel. Use the offline Hub cache that
contains both approved snapshots. [Native runtime and assets](docs/native-continuous-candidate.md)

Build the compatibility wheel from the reviewed upstream commit if the wheel
is missing from your wheelhouse. The builder verifies the source inventory
and updates the dependency metadata to match the installed training runtime.

```sh
python -m pip install 'build>=1,<2' 'setuptools==84.2.1' 'wheel==0.48.0'
git clone https://github.com/multimodal-art-projection/YuE.git ../yue-upstream
python -m release_tools.build_torch213_native ../yue-upstream --out wheels
python -m pip install --find-links wheels '.[native,merge,vibe]'
```

Choose the command for the base model. Set `NANOGPT_API_KEY` and install FFmpeg
on PATH. The writer receives the brief and the judge hears the generated songs.

```sh
yue2-vibe-train --cache-dir "$CACHE" --vibe "intimate piano trio" --out runs/trio
yue2-ftw-vibe-train --cache-dir "$CACHE" --vibe "intimate piano trio" --out runs/ftw-trio
```

Each command pins its own base and VAE. The FTW command uses the 38-layer
4.6B model and its own optimizer settings. To customize the 3B runtime,
save the local options as `yue2.json`. These are the generator and
decoder revisions used for the matched waveform renders.

```json
{
  "cache_dir": "/models/huggingface/hub",
  "device": "cuda:0",
  "revision": "14fc6c6f146441b1dd6363fcb2e01e82a6914cb7",
  "vae_revision": "9a94e1d0ea9f8087e98f77fa88df4a4068104d2a"
}
```

Use the runtime’s GPU admission settings when sharing an accelerator.

```sh
particle-music-vibe train --model yue2-3b --options yue2.json \
  --vibe 'Intimate acoustic piano with clearly articulated notes' --out runs/piano
```

The writer proposes different original songs and multiple captions per song.
The collector evaluates matched native waveforms with identical lyrics and
seed. It keeps the caption and semantic continuation from each successful
treatment. The trainer measures neutral and target AR hiddens with matched
histories at four and 24 semantic tokens. The histories come from the exact
two judged clips. Both captions are evaluated on each distinct retained
history. YuE2 then fits the shared RAW ParticleGAN adapter.

For fresh 3B and FTW fits, Export v2 groups the histories by song and
tests a correction to the final up projections on those training responses.
The full checkpoint and earlier snapshots stay unchanged. The delivered
`slider.safetensors.export-v2.json` binds the file digest to the accepted
correction or the decision to keep the original weights (`identity`).
Distillation uses the delivered slider at its selected strength.

The trainer compares strengths 0.25, 0.5, 0.75 and 1 against Off on the same
development songs at the final checkpoint. The largest mean gain among intact
settings wins. Ties go to the lower strength. Playback at 1× applies that choice.

The trainer saves fresh Off and On MP3s without sending them to the judge.
It verifies that `slider.safetensors` reproduces the first On sample at 1×.
`outcome.json` records the selection and `leaderboard.md` links the samples.
Each source retains its own dose in a signed merge.
[Shared protocol and recovery](https://github.com/HyperGAN/particle-sliders/blob/develop/packages/particle-sliders-vibe/README.md#train-and-replay-a-music-vibe)

```sh
particle-music-vibe replay --model yue2-3b --options yue2.json \
  --outcome runs/piano/outcome.json --out reference.mp3
```
