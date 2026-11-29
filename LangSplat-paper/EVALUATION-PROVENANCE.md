# Evaluation protocol provenance audit — 2026-11-11

## V1 repository: verified scope

Fetched official `minghanqin/LangSplat` main and checked remote branches/tags. Main is `d70edb86df0fcbda19dc0d9739a3e5140a5e65fc`; the remote advertised only main and no tags. The reachable eval directory history contains `26ed214` (2024-03-27, update the eval code). The directory contains `eval.sh`, `evaluate_iou_loc.py`, `openclip_encoder.py`, `utils.py`, `colormaps.py`, `colors.py`.

`eval/eval.sh` selects teatime and `lerf_ovs/label`, calls `evaluate_iou_loc.py`, and passes `--json_folder`. The parser reads `frame_*.json`; the evaluator calls `eval_gt_lerfdata`, `activate_stream` and `lerf_localization`. This is a LERF entry point, not a complete 3D-OVS PNG-mask evaluator. No standalone 3D-OVS entry was found in the fetched main tree or the reachable eval-directory history. This bounded search cannot establish that no private, deleted or separately distributed implementation ever existed.

- Official tree: https://github.com/minghanqin/LangSplat/tree/d70edb86df0fcbda19dc0d9739a3e5140a5e65fc/eval
- Issue20: https://github.com/minghanqin/LangSplat/issues/20 — the owner says evaluation code was released; code supplied in the discussion is a user's code, not automatically an author-approved reference implementation.
- Issue36: https://github.com/minghanqin/LangSplat/issues/36 — asks how to evaluate 3D-OVS with the LERF-oriented release.
- Issue68: https://github.com/minghanqin/LangSplat/issues/68 — requests Table5 evaluation code; no resolving implementation was visible in the fetched discussion.

## V2 is a distinct reference, not V1 confirmation

Sources inspected:
- V2 main advertised at audit time: `1667303d5c111a5b62f69b9b8991d80045e92b5f`; pin this revision when repeating the comparison.
- https://github.com/ZhaoYujie2002/LangSplatV2/blob/main/eval_3d_ovs.py
- https://github.com/ZhaoYujie2002/LangSplatV2/blob/main/eval_3d_ovs.sh

The Python parser defaults to .4, but the released shell passes **.25** and `--quick_render`. The generic segmentation function applies 29px half-blend smoothing, per-map minmax, 2x-1/clipping, and 7px majority smoothing. Its confidence loop starts at `range(1,n_head)`, leaving head0 at zero. Padding uses valid-count averaging, unlike our reflected OpenCV border. V2 also uses a different language representation and cannot directly run on V1's compressed latent checkpoints without an adapter.

Our `calibrated-diagnostic` deliberately differs: fixed .4, considers all three heads, handles empty masks explicitly, uses reflected borders, decodes V1 AE latents. These differences were not selected using GT and are not silently changed to chase another score. Author/self results **90.0654% / 89.1346%** remain valid *within this explicitly named local profile*, not verified V1 paper results or exact V2 official-script results.

## Reporting decision

2026-11-17: user requested proceeding with an existing protocol. Working interpretation is to freeze the already evaluated `calibrated-diagnostic` local profile (29px half-blend, minmax/2x-1, threshold .4, 7px majority, all-head predicted-mask mean selection, reflected borders), with author/self baselines 90.0654%/89.1346%. This is not a claim that the user or senior confirmed original V1 equivalence. Future comparisons must use the same profile without scene/class-specific tuning. The original `v1-supplement` entry and results remain available; the CLI default is unchanged. Senior-provided code, if later obtained, must be evaluated separately rather than silently replacing this baseline.

Keep the V1 supplementary-rule adapter and the alternative calibration profile as separate reported protocols. Do not infer protocol identity from a close numerical score. Exact V1 Table5 reproduction remains unverified until an authoritative evaluator/configuration can resolve the missing details. Further method comparisons must freeze the same profile across variants and disclose this limitation.
