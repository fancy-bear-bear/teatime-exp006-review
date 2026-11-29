# LangSplat paper-configuration reproduction

Current priority (user request, 2026-11-11): establish the original LangSplat baseline before continuing independent 3DVLGS experiments.

## Completed full-view teatime round (2026-11-17/18)

The user selected teatime because the public author-model/AE folders contain sofa and teatime, while the public preprocessed folder contains only sofa. This is a LERF scene, not a second 3D-OVS scene.

| Released LERF code, fixed 30px / threshold .4 / peak level selection | Query-view mean IoU | Localization |
| --- | --- | --- |
| Author checkpoint control, rechecked | 64.9842% | 88.1356% (52/59) |
| Independently trained RGB, AE and three language levels | 61.6109% | 88.1356% (52/59) |

All 177 native 988x730 images were used. SAM/CLIP supervision was independently generated (39,068 vectors), AE trained 100 epochs, and language levels each trained 30k from our own completed RGB model. Supplied photos/SfM/calibration/labels remain dataset inputs. All final RGB attributes match initialization bit-for-bit; all three models contain 2,147,224 points and only the language optimizer group. Each language stage took about 30.7–30.8 minutes and peaked at 6,211.05MiB PyTorch allocation; observed total GPU memory was about 7,200MiB. The remaining segmentation gap is 3.3733 percentage points, not a full paper-quality success claim. The paper reference for teatime is 65.1% / 88.1%, not sofa's 90%.

Compatibility optimizations retained the training math: CLIP eval batches of 16 (actual batching cosine check >.9999); tiled integer-exact GPU mask intersections with official NMS decisions preserved on eight fixtures and four real same-input mask groups; optional AE anomaly-debug tracing disabled, with exact five-step loss/parameter/BN equivalence and finite-loss checks retained. Whole SAM reruns were not bitwise identical, which is explicitly recorded separately. One critical-battery sleep invalidated the CUDA context; completed views were preserved and the process resumed. Process-scoped idle-sleep prevention was added, with no permanent power-policy changes or recurring jobs.

Entry: `run_teatime_original_pipeline.ps1`; preprocessing: `preprocess_teatime_original.py`. The completed-run guard prevents accidentally retraining a matched AE against existing language checkpoints. The original V1/LERF core training code and optimizer defaults remain unchanged; the runtime caveat above still applies. Full logs/results remain local:
- `E:/langsplat-data/official/trained/teatime-eval-original/metrics.json`
- `E:/langsplat-data/official/trained/teatime-verification.json`
- `E:/langsplat-data/official/trained/teatime-comparison.json`
- `E:/langsplat-data/official/trained/teatime-report/artifact-manifest.json`
- `E:/langsplat-setup/teatime-original-pipeline-fast-ae-20261117.log`

`eval/summarize_teatime_run.py` regenerates paired diagnostics and figures without choosing new checkpoints, queries or thresholds. Frame129/apple shows additional false-positive regions despite both models selecting level1. Other pairs improve, so the remaining gap is not established as a single implementation error. Do not silently retune this protocol or combine these scores with sofa's separate calibrated profile.

## Sources and versions

- Official LangSplat: https://github.com/minghanqin/LangSplat , root commit `d70edb86df0fcbda19dc0d9739a3e5140a5e65fc`. The optimizer `train.py` itself is unchanged since the author's initial commit `4515c680cf1e1677c4ea4123eb3766aa51ba4ee6`.
- CVPR main paper: https://openaccess.thecvf.com/content/CVPR2024/papers/Qin_LangSplat_3D_Language_Gaussian_Splatting_CVPR_2024_paper.pdf
- Supplement: https://openaccess.thecvf.com/content/CVPR2024/supplemental/Qin_LangSplat_3D_Language_CVPR_2024_supplemental.pdf
- Main-paper reference values: teatime IoU 65.1%, localization 88.1%; 3D-OVS sofa mIoU 90.0%.

## Training configuration

| Stage | Original setting retained |
| --- | --- |
| RGB | 30,000 iterations; original L1/SSIM objective, LR schedule, SH progression, density/pruning/opacity reset; no point cap |
| Data | All input views; no extra annotation-image holdout; default resolution `-1` (upstream caps image height at 1080) |
| SAM/CLIP | Author-preprocessed complete sofa inputs; SAM ViT-H / OpenCLIP ViT-B/16; no local low-resolution pseudo-label substitute |
| Autoencoder | All 28 sofa views / 6,340 supplied feature vectors; original architecture, loss, batch 64, 100 epochs, LR .0007; trial seed 0 (AE seed not specified by authors) |
| Language | Original frozen RGB geometry/opacity/SH; learn only three-dimensional language features, LR .0025, 30,000 iterations independently for levels 1/2/3 |
| Initialization | Sofa uses the author's supplied RGB checkpoint as allowed by the original two-stage workflow; language features and AE are retrained, not borrowed from trained language models |

The complete teatime RGB model is also independently trained here from the official 177 images at 988×730. It is not replaced by an author model. The author teatime checkpoints are separately labeled evaluation controls.

## Required compatibility deviations

- Runtime: Windows, Python 3.8.20, Torch 2.4.1+cu118, CUDA 11.8. The repository's environment.yml specifies Python 3.7.13 / Torch 1.12.1 / cudatoolkit 11.6. This is original training configuration on a compatibility runtime, not a version-identical or bitwise environment reproduction.
- Rasterizer: root repository still pins `329f8e8`, whose RGB backward path reads language-feature memory even when `include_feature=False`. A full-resolution run failed at step 1,404; synchronous replay localized the backward failure. We use the author's accepted upstream fix `54a37482ce9ef10413df7e2545211a191c644598`, which only guards that read. The actual failed backward snapshot returns finite gradients after rebuilding. No training hyperparameter was reduced to work around this bug.
- CUDA build uses UTF-8 host compiler flags on Windows, without algorithm modifications. An isolated venv at `E:/langsplat-envs/official-runtime` inherits the existing CUDA Torch stack and installs its own corrected rasterizer.
- AE dataset basename handling is portable, and Windows data-loader workers are zero. Output/checkpoint paths are made explicit. Architecture, losses, batch size and training steps are retained.
- Language training caches immutable camera/level supervision tensors. Two actual sofa views match the native loader bit-for-bit, including masks; repeated calls reuse the same storage. Sampling, targets, losses, learning rates and iterations are unchanged. This reduces repeated CPU loading and indexing, rather than reducing the experiment.
- LERF evaluation calls the original `activate_stream` / `lerf_localization`. AE decoding is batched to limit memory; scores match the original function within 1e-6 on the equivalence test. Majority filtering is a bit-exact vectorization of the original clipped neighborhoods. No relevance normalization, threshold or level-selection rule is changed.
- The supplement describes a 20-pixel mean filter for LERF, while the released evaluator hard-codes 30. This reproduction's released-code control keeps 30 and threshold .4; this discrepancy must be reported, not tuned using GT.
- The repository does not release a 3D-OVS evaluator. The sofa adapter implements the supplement's threshold .4 and maximum predicted-mask mean-response rule, with no GT-based level selection or LERF normalization/smoothing. Supplied 4096×3072 alpha masks are resized nearest-neighbor to the upstream default 1440×1080 render size. This adapter is explicitly an independent implementation of the published rule.

## Integrity correction for earlier experiments

The old independent 3DVLGS diagnostics and RGB smoke trials used the old rasterizer's `include_feature=False` path. They therefore include an identified undefined memory read. This does not prove every previous numerical result changed, but they must be revalidated under the fixed runtime before serving as controls or evidence about method quality. Historical artifacts are preserved rather than overwritten.

## Entry points and artifacts

### Completed sofa round (2026-11-11)

Follow-up calibration diagnostic: with frozen weights and a predeclared V2-inspired postprocessor, author/self-trained sofa mIoU becomes **90.0654% / 89.1346%**. Invoke `eval/evaluate_3dovs_original.py --profile calibrated-diagnostic` with a separate output directory. The default remains `v1-supplement`. The alternative uses 29px half-blend smoothing, per-map minmax and 2x-1 clipping, threshold .4, 7px majority filtering, and GT-free predicted-mask mean-response selection. It is NOT a verified V1 paper protocol or an exact V2 evaluator. No GT-based parameter/prompt/checkpoint selection was used. Retain both protocols in reports; this is postprocessing evidence, not a VACA/model improvement or full-paper reproduction. Reference: https://github.com/ZhaoYujie2002/LangSplatV2/blob/main/eval_3d_ovs.py .

All three levels completed 30,000 iterations. Final checks confirm 795,485 points, bit-identical frozen RGB attributes and only the language-feature optimizer group. Under the independent supplementary-rule evaluator, self-trained AE/language mIoU is 39.3759%; the separate author-model/author-AE control is 34.6486%. Both are far below the paper reference of 90%. These are unresolved reproduction diagnostics, not validated paper-equivalent scores or evidence that self-training outperforms the authors. Preserve the masks and checkpoints; audit the control/feature/evaluation chain before downstream VACA experiments. Upstream reports related sofa/grey-sofa reproduction issues at https://github.com/minghanqin/LangSplat/issues/20 and an evaluator request at https://github.com/minghanqin/LangSplat/issues/68 . Do not silently substitute later LangSplatV2 evaluation rules or tune thresholds against GT.

- `reproduce_official.py`: original optimizer, complete views/default resolution/30k guard, status and source/binary hashes.
- `download_author_reference.py`: separate author-model control, CRC/SHA256-verified checkpoints and AE; not our training results.
- `download_preprocessed_sofa.py`: complete author preprocessing, RGB initialization and labels.
- `run_autoencoder_original.py`: retrain AE; encoded results use `language_features_dim3_retrained`, preserving supplied latent files.
- `run_paper_pipeline.ps1`: finish RGB prerequisite, author LERF control, then independent sofa language levels 1/2/3.
- `render_sofa_trained.py`, `eval/evaluate_3dovs_original.py`: native/default rendering and paper-rule mask evaluation.
- `test_official_cuda_fix.py`: replay the actual failed backward call (local snapshot excluded from Git).
- `eval/test_streamed_equivalence.py`, `eval/test_3dovs_selection.py`: numerical/binary equivalence and GT-free selection checks.

All data, models, logs and results are under `E:/langsplat-data/official` and `E:/langsplat-setup/official-*`. Full research records remain in the Obsidian vault. No model has reached paper-quality reproduction merely by completing its step count; compare measured semantic metrics after all required stages.

### Fixed-supervision diagnostic

`eval/diagnose_sofa_supervision.py` bypasses Gaussian training and applies the same fixed .4 threshold / predicted-mask mean selection directly to SAM/CLIP supervision. The raw CLIP inputs give mIoU52.5708%; our AE encode/decode gives50.8263%; author AE encode/decode gives39.5118%. These are input/codec diagnostics, not trained Gaussian results or a proven upper bound. They show that the gap cannot be attributed solely to insufficient Gaussian training iterations. Record: `E:/langsplat-data/official/author-control/sofa-supervision-diagnostic.json`.

The separately released original dim3 latents do not match the downloaded author AE's encoding (view02 mean cosine -0.1221); this establishes different coordinates across released preprocessing artifacts, not that the downloaded author Gaussian model and AE are necessarily mismatched. Our retrained AE and re-encoded supervision are paired explicitly. No threshold, query prompt or checkpoint was selected using GT scores.
