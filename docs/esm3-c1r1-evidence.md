# ESM3 C1R1 environment and routing evidence

Base: `26b0bc2b771e3e419ea74f445a5f35cc094a1509` (clean official head before edits).

## Environment

Task-owned environment: `/workspace/.musa-895aacfa-a1e4-4aa8-9acf-813cfb834fa3-venv`.
It uses CPython 3.10.12 because no 3.12 runtime was reachable; the repository's
focused imports and tests execute successfully in this isolated environment.
PyTorch is the CPU-only `2.2.2+cpu` build. The complete `uv pip freeze` output is
in [`esm3-c1r1-requirements.lock`](esm3-c1r1-requirements.lock); its SHA-256 is
`3838ae89347f794dbba0b78190a7bfbc970cb03caf39ce66d5cb149c79a2c72f`.
The Transformers dependency is the project fork at commit
`ef32577f55da19a4989cd7b22e004dc43a4998cb`.

## Executed commands

All commands below ran with `OMP_NUM_THREADS=2` and the task environment's Python.

| Command | Exit | Result |
| --- | ---: | --- |
| `python -c 'import torch; import esm.models.esm3; import esm.models.vqvae'` | 0 | Imports clean; `torch==2.2.2+cpu`, CUDA=False, MUSA absent |
| `python -m pytest -q -n 0 tests/test_esm3_device_routing.py` | 0 | 6 passed, 0 skipped |
| `python -m pytest -q -n 0 tests/oss_pytests/test_output_attentions.py` | 0 | 7 passed, 0 skipped |

The final source hashes are:

* `esm/models/esm3.py`: `ade63ab9063dd8e6b6ea8b4a99043e9a2c7d43702f1c58e36b91ba961ab782d4`
* `esm/models/vqvae.py`: `da66c088937e9f7e3ae41953111d85e501730cedcbcf808cda1118300fd38fd3`
* `tests/test_esm3_device_routing.py`: `ce8954ea68489c44af4e551b99b6f2268b75df7abbee6e93523f7e77d8a82e85`

## Frozen weight and comparison contract

No open weights were acquired and no weight artifact or CPU/GPU comparison result
is claimed here. The later weight task must acquire exactly the snapshot already
specified by this repository: `snapshot_download(repo_id="biohub/esm3-sm-open-v1")`,
which supplies `esm3_sm_open_v1.pth`, the structure encoder/decoder/function
decoder files, and tokenizer data. It must record the resolved Hugging Face
snapshot revision and SHA-256 for every file before comparison.

The prospective comparison input is frozen as the same model snapshot, identical
serialized `ESMProteinTensor` input, CPU versus MUSA/CUDA device selected explicitly,
`torch.bfloat16` autocast on the accelerator backend, CPU reference in float32,
`OMP_NUM_THREADS=2`, and a recorded seed. Since no weights or input artifact were
downloaded in C1R1, those hashes and numerical outputs are intentionally absent.
