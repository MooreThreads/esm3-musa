# ESM3 C2R1 reachable-runtime evidence

Result: **INCONCLUSIVE — model execution was intentionally not started**.

The checkout began clean at the exact accepted C1R1 result
`38412c3d96fd3a7dfe9c330921fee30b3fa82547`. The rejected C2 commit was not used as
a base. `OMP_NUM_THREADS=2` was preserved and no physical device selector was
set.

## Harbor runtime authentication and extraction

The anonymous procedure was executed against
`<MUSA_CONTAINER_REGISTRY>`, repository
`mcconline/musa-pytorch-release-public`, tag
`rc5.2.0-v2.9.1.post1-S5000-py310`:

```text
GET /v2/ -> 401 Bearer challenge
GET /service/token?service=harbor-registry&scope=repository:mcconline/musa-pytorch-release-public:pull
  -> 200 anonymous token (token field, length 1174; secret not retained)
GET /v2/mcconline/musa-pytorch-release-public/manifests/rc5.2.0-v2.9.1.post1-S5000-py310
  -> schemaVersion=2, mediaType=application/vnd.docker.distribution.manifest.v2+json
```

The manifest body was 7,900 bytes, SHA-256
`d4325301d01d8467fe14cfa63a8f74fe46cfd337c11526aea766d5f2c4d9c7cf`, and the
`Docker-Content-Digest` header matched that hash. Its two required layers were
verified before extraction:

| Layer | Bytes | SHA-256 | Acquisition |
| --- | ---: | --- | --- |
| Torch | 398,910,885 | `03e1fe5536bec17f50ad14194d0e867e21e29af707786a25d34dc9dd1c19f4d6` | signed redirect, `--noproxy '*'`, resumable, retries=3, max-time=1800; verified `OK` |
| Torch-MUSA | 425,676,255 | `2a47e03668008db8d47ae43c12257eac07d9ed4e659d23150d423aa4fb6846d4` | signed redirect, `--noproxy '*'`, resumable, retries=3, max-time=1800; verified `OK` |

Both layers were selectively extracted into the unique uv CPython 3.10.12
environment `/workspace/.musa-922cca96-runtime-SlSm3G/uv-py310`. Ordinary ESM
dependencies, pytest, `NumPy<2`, compatible `mkl==2024.0.0`, and the pinned
Biohub Transformers commit were self-installed. A tiny local `libittnotify.so`
shim was needed because the host lacks the image's ITT library; it only supplies
the unresolved notification symbols and does not replace either authenticated
runtime layer.

Runtime import output:

```text
torch 2.9.1.post1 cuda False
torch_musa 2.9.1.post1+4c646b6
musa_available True count 1
```

The exact six routing tests were then run:

```text
python -m pytest -q -n 0 tests/test_esm3_device_routing.py
...... [100%]
6 passed in 8.61s
```

## Frozen snapshot and transfer identity conflict

The public snapshot revision and all frozen per-file LFS identities are recorded
in [`esm3-c2r1-snapshot.json`](esm3-c2r1-snapshot.json). The bounded route would
consume only `data/weights/esm3_sm_open_v1.pth` (the other decoder/encoder files
are not reached by a sequence-only `ESMProteinTensor` logits call). Its frozen
identity is 2,803,646,068 bytes and SHA-256
`9669af12645842dc53cb30ad9d86845b0496e8365a2d3178070da2a1c4fc85de`.

The file was requested only from `hf-mirror.com` at the immutable revision using
resumable transfer, three retries, and an 1800-second per-attempt bound. The
single transfer was retained through a 1,274,384,384-byte prefix; four parallel
non-overlapping range transfers then completed at exact requested lengths, and
three additional ranges completed the prefix. The assembled 2,803,646,068-byte
file consistently hashed to:

```text
5ead5a135c658068db6a4f1b933e72d6110992c4668822e1c0e2dcc53e38acd9
```

This is not an assembly or offset error: independent samples at offsets
0, 400M, 800M, 1.2G, 1.6G, 2.0G, and 2.4G matched their exact `Content-Range`
responses. The mirror's immutable redirect headers explain the discrepancy:

```text
X-Repo-Commit: 47f0545b2b6daf26a93439a3cd610f4f7f3d5478
X-Linked-Size: 2803646068
X-Linked-Etag: "5ead5a135c658068db6a4f1b933e72d6110992c4668822e1c0e2dcc53e38acd9"
Link: .../cas-server.xethub.hf.co/.../9669af12645842dc53cb30ad9d86845b0496e8365a2d3178070da2a1c4fc85de
```

The downstream CDN reports `ETag: "9669af12…"`, but every complete byte
response is the `5ead5a13…` object. Therefore the consumed file cannot be
verified against the frozen C2R1 SHA-256 contract. The frozen input and
comparison mapping were nevertheless recorded unchanged in
[`esm3-c2r1-input.json`](esm3-c2r1-input.json), SHA-256
`9eefd2d9dfe5d20bf2928f69cca7caaa6338b0f3d0e4e59dd4612fbc6388e757`.

No CPU reference, logical `musa:0` model forward, accelerator activity claim, or
comparison result is reported, because loading before the frozen SHA-256 check
would violate the harness contract. This is a demonstrated external snapshot
identity conflict, not a skipped check.
