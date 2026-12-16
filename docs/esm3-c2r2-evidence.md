# ESM3 C2R2 authoritative-LFS evidence

Result: **NO_GO — demonstrated immutable-object identity failure; execution was
correctly refused.**

The checkout began clean at the exact accepted C2R1 result
`2375d637cc56a1ba0f1e5612646b55011eb00aa7`. `OMP_NUM_THREADS=2` was preserved.
The assigned accelerator was not selected physically and no model route was
started after the identity failure.

## Authoritative revision and pointer

The public Hugging Face model page identifies the verified immutable revision as
`47f0545b2b6daf26a93439a3cd610f4f7f3d5478`. The official file page reports Xet
hash `9669af12645842dc53cb30ad9d86845b0496e8365a2d3178070da2a1c4fc85de`, but
also reports the file SHA-256 as
`5ead5a135c658068db6a4f1b933e72d6110992c4668822e1c0e2dcc53e38acd9`:

* https://huggingface.co/biohub/esm3-sm-open-v1/tree/main
* https://huggingface.co/biohub/esm3-sm-open-v1/blob/main/data/weights/esm3_sm_open_v1.pth

The immutable revision API response was fetched through the public mirror
endpoint (the direct host was unreachable), saved as
`.musa-b2e63fd3-evidence/hf-revision.json`, and has SHA-256
`a4d091cf9227446fb0924e4fb4627d07795d04d19c1afb113a26d5cbfa9524ad`. Its
`blobs=true` entry authenticates:

```text
revision=47f0545b2b6daf26a93439a3cd610f4f7f3d5478
file=data/weights/esm3_sm_open_v1.pth
size=2803646068
lfs.sha256=5ead5a135c658068db6a4f1b933e72d6110992c4668822e1c0e2dcc53e38acd9
blobId=6d04c7a9fa293377b8245b1c6263a1f7baca87c6
```

The immutable Git blob was independently read from a no-checkout clone at the
same revision and contains the same 135-byte pointer. The saved pointer has
SHA-256 `f64c17030b49815a2c4c116be3511627b214c46425dbda724e03cb4b11609281`.
Thus the required task contract's claim that `9669af12…` is the authoritative
Git-LFS oid is contradicted by the authoritative revision itself. It cannot be
accepted or used as a SHA-256 content identity.

## Transfer and runtime checks

The accepted C2R1 Harbor authentication was repeated. The manifest was 7,900
bytes, SHA-256
`d4325301d01d8467fe14cfa63a8f74fe46cfd337c11526aea766d5f2c4d9c7cf`, with
authenticated layer hashes:

```text
torch       03e1fe5536bec17f50ad14194d0e867e21e29af707786a25d34dc9dd1c19f4d6  398910885
torch-musa  2a47e03668008db8d47ae43c12257eac07d9ed4e659d23150d423aa4fb6846d4  425676255
```

Both layers were completely downloaded with `curl -C -`, three retries, and
`--max-time 1800`, and their hashes matched. They were extracted into the
task-owned runtime. A direct Xet client transfer was started with four
concurrent range requests and the same 1,800-second bound, but it began
reconstructing the prohibited `5ead5a13…` object. It was interrupted at 283 MB;
the partial file was never loaded and is not evidence of acquisition.

The required six routing tests and CPU reference therefore could not be
truthfully reported as passing: the runtime's MKL dependency installation was
still incomplete when the authoritative pointer contradiction was established,
and no model execution was attempted. No logical `musa:0` route, accelerator
activity, output comparison, fallback, or GO claim is made.

The frozen C2R1 input and unchanged seven-output mapping remain in
`esm3-c2r1-input.json`; the required model identity check in
`tools/esm3_c2r1_forward.py` would reject the authoritative `5ead5a13…` file
against the task-mandated `9669af12…` value before loading.
