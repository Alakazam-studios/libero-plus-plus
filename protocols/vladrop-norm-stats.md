# VLADrop: normalisation statistics

VLADrop is scored with its authors' checkpoint `s1ghhh/VLADrop_pi05_LIBERO-Plus_Baseline` on Hugging Face, at revision
`3eeb836e`, under the pi0.5 protocols (`ee3f0803` on LIBERO-Plus, `e3356e4c` on LIBERO-Plus-Plus;
[README.md](README.md)) with one declared change: the normalisation statistics.

The pi0.5 protocols pin the normalisation statistics of the public `pi05_libero` checkpoint (sha256 `b3a44bb2`). VLADrop
was trained on LIBERO-Plus with statistics of its own, so its passes serve the statistics file that ships inside its
checkpoint instead. Nothing else of the protocol changes.

| item | value |
|---|---|
| checkpoint | `s1ghhh/VLADrop_pi05_LIBERO-Plus_Baseline`, revision `3eeb836e` |
| weights, `model.safetensors` (7,473,091,464 B) | sha256 `dcb29bf111623f6add545694943b274cf29c5f4b2dbba3b545b0f3f6b39263f4` |
| normalisation statistics, `assets/local/libero_plus_lerobot/norm_stats.json` of the checkpoint | sha256 `6640097d77f8e2d6f073e004a8f1f1dd3f4d00a411aa0aadfb831c89b170ea2d` |
| model config | openpi `pi05_libero` (action horizon 10, action dimension 32) |
| instruction | as shipped, no rewrite (decode off) |
| passes | one per set, pass index 0: `results/vladrop-lp.jsonl.gz`, `results/vladrop-lpp.jsonl.gz` |

The server checks the sha256 of the statistics file it loads before it accepts a request, and refuses any other file.

VLADrop's own training recipe names the openpi config `pi05_libero_plus`; we serve it with `pi05_libero`, which has the
same model shapes (a shape mismatch would fail at load). We did not check that the two configs apply the same input
transforms.
