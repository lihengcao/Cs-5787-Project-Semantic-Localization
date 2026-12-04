# Semantic-Aware 3D-Grounded Floorplan Localization

**CS 5787 Deep Learning (Fall 2026) final project.** Manaswita Kodali (mk2774), Liheng Cao (lc2332), Jiatong Xu (jx429)

An extension of [SceneAligner](https://github.com/Cornell-VAILab/SceneAligner) ([paper](https://arxiv.org/abs/2605.22581), [project page](https://Cornell-VAILab.github.io/SceneAligner)) by Cho, Cai, and Averbuch-Elor (NeurIPS 2026). Building on the original implementation, we introduce open-vocabulary semantic representations, multi-view semantic consensus, and reliability-aware fusion with DINOv3 features to improve floorplan localization.

![teaser](./assets/teaser.png)
> SceneAligner reconstructs a gravity-aligned 3D point cloud from photos and aligns it to a 2D floorplan, localizing the photos within it.

## What the project does

SceneAligner matches DINOv3 features of a top-down density map (from the 3D reconstruction) against DINOv3 features of the floorplan. Purely geometric features are ambiguous when different regions have similar layouts. We add a semantic channel:

1. **Semantic maps on both sides.** Floorplan cells and photo pixels get labels (wall, door, window, optionally rooms), encoded with a CLIP text encoder (`openai/clip-vit-base-patch16`, 3 prompt templates), so labels live in an open-vocabulary embedding space.
2. **Multi-view consensus.** Photo semantics are lifted onto the reconstructed points and projected top-down. Per cell, CLIP embeddings are fused by confidence-weighted averaging, and the agreement between views gives a reliability score `rel = ‖μ‖ · (1 − exp(−n_obs/τ)) · cos(μ̂, label)` in [0, 1].
3. **Adaptive fusion.** A small trainable `SemanticAdapter` (MLP 512→256→128) projects CLIP patch features, and patch similarity becomes `S_ij = ⟨g_i, g_j⟩ + λ_sem · rel_i · rel_j · ⟨s_i, s_j⟩` (`g` = DINOv3, `s` = semantic). Reliable semantics disambiguate similar regions; unreliable ones fall back to geometry. Training adds a semantic contrastive loss (`--alpha_sem`).

`--sem_mode` selects the variant, which doubles as our ablation: `none` (original SceneAligner), `uniform` (semantics without reliability weighting), `consensus` (full method).

## Changes We Made

**New files**

| Path | Purpose |
|---|---|
| `scenealigner/semantics.py` | CLIP text encoder, compact semantic-map I/O, patch pooling, and multi-view top-down consensus with reliability |
| `scenealigner/sam3.py` | Open-vocabulary SAM 3 concept segmenter (`facebook/sam3`, cached vision features) and compact 2D mask disk cache |
| `demo_comparison.py` | Before-vs-after slide demo & failure-analysis panel generator (`--sort wins|regressions|both`, 2D + headless 3D `viser` renders) |
| `runners/` (`pipeline.py`, `run_vm.py`, `setup_vm.sh`, `sync.sh`, `colab.ipynb`, `colab_prelim.ipynb`, `colab_demo.ipynb`) | Resumable prep → train → official val `λ`-tune → eval runners for GPU VMs and Colab, with GCS caching and demo generation |
| `tests/` | 80 unit tests (semantics, SAM 3, fusion, training resume, val tuning, demo, runner), run with `pytest` |
| `pyproject.toml` | pytest and pyright config |

**Modified files**

| Path | Change |
|---|---|
| `scenealigner/inference.py` | `SemanticAdapter`, `compute_fused_sim_matrix`, adapter save/load; `estimate_correspondences` and `align_to_floorplan` take `sem_mode`, `lambda_sem` and semantic maps |
| `scenealigner/training.py` | Dataset loads and rotates/crops semantic maps with the images; collate pools them to patches; adds `semantic_contrastive_loss`; fused logits in the feature-matching loss |
| `scenealigner/structured3d.py` | `VAL_SCENES`, `render_semantic_floorplan`, `load_semantic_floorplan`, `load_view_gt_semantics` (NYU40 labels → CLIP palette), colorized semantic floorplans |
| `train.py` | New flags `--sem_mode --lambda_sem --alpha_sem --sem_dim --init_lora --freeze_lora` (train only the adapter), `--resume --save_every --scene_ranges --stop_after_epoch --sync_gcs_uri` |
| `prepare_s3d.py` | Also writes floorplan, photo (`gt` or `sam3`) and consensus-density semantic maps; `--no_semantics --include_rooms --photo_sem_source --structural_photo_semantics --sam3_model --sam3_score_thr --sam3_cache --clip_model --resume` |
| `evaluate_s3d.py` | `--sem_mode/--sem_modes` (paired RNG across modes, shared reconstructions), `--photo_sem_source gt|sam3|none`, `--sam3_cache`, `--semantic_adapter --lambda_sem --recon_cache --output_dir --resume --scenes --max_scenes`, GCS sync |
| `requirements.txt`, `.gitignore` | Adds `transformers` (CLIP + SAM 3) and `accelerate`; ignores `notes/` and `.pytest_cache/` |
| `demo.py`, `evaluate_c3.py`, `prepare_c3.py`, `scenealigner/{preprocess,evaluation,viewer,visualization}.py` | Type annotations only (no behavior change) |

With `--sem_mode none` (the default) the code reproduces the original method; C3 evaluation and training are unchanged.

## How to run our additions

Install as below, then verify with `python -m pytest -q` (no GPU or data needed). Our semantic experiments use [Structured3D](https://structured3d-dataset.org/) (train scenes 0–2999, test 3250–3499), extracted to `<S3D>/scene_*`.

```bash
# 1. Training data incl. semantic maps and reliabilities (pass --photo_sem_source sam3 --sam3_cache <cache> for SAM 3)
python prepare_s3d.py --s3d_root <S3D> --output <s3d_data>

# 2. Train the semantic adapter on top of the frozen released Structured3D LoRA (use --sem_mode uniform for the ablation)
python train.py --data <s3d_data> --output <run> --init_lora jhcho99/SceneAligner/structured3d --freeze_lora \
  --sem_mode consensus --lambda_sem 0.5 --alpha_sem 0.2 --epochs 10 --resolutions 512 --min_points 1000 --resume

# 3. Evaluate all three modes in one pass (recalls as in Table 3: Pos@0.1/0.5/1.0m, Ang&Pos@(30,1m))
python evaluate_s3d.py --s3d_root <S3D> --checkpoint_dir <run> --sem_modes none uniform consensus \
  --recon_cache <recon_cache> --output_dir <eval_out>          # results: <eval_out>/eval_s3d_<mode>.json
```

Or run everything with the runner (needs `S3D_BASE_URL` in `.env`, plus `HF_TOKEN` with `facebook/sam3` access for `--photo-sem-source sam3`; `runners/colab.ipynb` runs Step 1 zero-shot eval + Step 2 SAM 3 fine-tune/eval together):

```bash
python runners/run_vm.py --stages prep train eval --chunks 0 1 2 --photo-sem-source sam3 --epochs 10 --sem-mode consensus --no-gcs
python runners/run_vm.py --stages smoke      # pytest + demo
```

## Structured3D Results (250 test scenes / 6,405 views)

All semantic runs train `SemanticAdapter` for 10 epochs (`--sem_mode consensus`, `--lambda_sem 0.5`) atop the frozen released Structured3D LoRA. For SAM 3 Step 2 runs, inference `λ_eval` was selected strictly on the official Structured3D validation split (`scenes 3200..3249`, 1,316 views) and evaluated once on the full test split (`scenes 3250..3499`, 6,405 views):

| Method | Train Data | Photo Sem | `λ_eval` | Pos@0.1m | Pos@0.5m | Pos@1.0m | Ang&Pos@(30,1m) |
|---|---|---|---:|---:|---:|---:|---:|
| `none` (released base SceneAligner) | — | None | — | 4.17 | 44.00 | 59.78 | 58.27 |
| SemRayLoc (ICCV 2025) | Full S3D | Predicted (closed-vocab) | — | 5.7 | 45.5 | 58.8 | 57.5 |
| Step 1 Zero-Shot GT Adapter (`uniform`) | 600 (GT) | SAM 3 (12-class) | 0.50 | 4.56 | 43.42 | 58.25 | 56.60 |
| Step 1 Zero-Shot GT Adapter (`consensus`) | 600 (GT) | SAM 3 (12-class) | 0.50 | 4.36 | 43.45 | 59.34 | 57.50 |
| **Step 2 SAM 3 (`uniform`, 200 sc)** | **200 (SAM 3)** | **SAM 3 (12-class)** | **0.15** *(val)* | **5.11** | **45.90** | **60.77** | **59.02** |
| **Step 2 SAM 3 (`consensus`, 200 sc)** | **200 (SAM 3)** | **SAM 3 (12-class)** | **0.15** *(val)* | **4.76** | **45.64** | **60.31** | **58.63** |
| **Step 2 SAM 3 (`uniform`, 600 sc)** | **600 (SAM 3)** | **SAM 3 (12-class)** | **0.15** *(val)* | **4.96** | **45.51** | **60.61** | **58.95** |
| **Step 2 SAM 3 (`consensus`, 600 sc)** | **600 (SAM 3)** | **SAM 3 (12-class)** | **0.15** *(val)* | **4.89** | **45.28** | **60.00** | **58.55** |
| GT Oracle Milestone (`consensus`, 600 sc) | 600 (GT) | GT Oracle | 0.50 | 4.73 | 45.90 | 61.25 | 59.67 |
| GT Oracle Milestone (`uniform`, 600 sc) | 600 (GT) | GT Oracle | 0.50 | 5.32 | 46.84 | 61.48 | 59.88 |

**Key findings:**
- **Open-vocabulary SAM 3 beats both baselines without test-set tuning:** Both 200- and 600-scene SAM 3 adapters outperform base SceneAligner (`none`) on all 4 metrics and beat SemRayLoc on `Pos@0.5m`, `Pos@1.0m` (up to `+1.97%`), and `Ang&Pos` (up to `+1.52%`), closing ~50–60% of the gap to the GT Oracle.
- **Reliability gating (`consensus`) protects against segmentation noise & high `λ`:** Zero-shot at `λ=0.5`, `consensus` outperforms `uniform` by `+1.09% @1.0m` across all 6,405 views, and on the official validation split (`3200..3249`) `consensus` stays flat across `λ ∈ [0.15, 0.50]` (`≤ 0.9%` spread) while `uniform` degrades by `2.0–3.6%` at higher `λ`.
- **Frozen-LoRA adapter saturates by 200 scenes:** Scaling from 200 to 600 SAM 3 training scenes yields comparable recall, pointing to upstream SAM 3 false positives (e.g., paneled cabinetry / glass partitions tagged as `door` / `window`) and single-view (`S=1`) observability as the next bottlenecks.

## Roadmap

- [x] Implement Structured3D semantic floorplans, CLIP category embeddings, reliability-aware semantic projection, adaptive fusion, semantic adapter training, and `none/uniform/consensus` evaluation.
- [x] Implement and unit-test multi-view semantic aggregation and consensus reliability estimation.
- [x] Replace ground-truth photo semantics with SAM 3-based open-vocabulary predictions and CLIP embeddings (`--photo_sem_source sam3`, `--sam3_cache`).
- [x] Run and evaluate SAM 3 Step 1 (zero-shot GT adapter) and Step 2 (200- & 600-scene SAM 3 fine-tuning with official val `λ` tuning and 250-scene eval), plus before/after 2D+3D demo & failure analysis (`demo_comparison.py`).
- [ ] Integrate and evaluate multi-view semantic consensus (`S ∈ {1, 2, 4, room}`) on Structured3D, comparing single-view vs. cross-view consensus reliability.
- [ ] Run structural post-filtering (12-class competition → `{wall, door, window}` filter) and unfrozen-LoRA (`--no-freeze-lora`) ablations.
- [ ] Extend semantic annotations and localization evaluation to C3 in-the-wild, including annotation propagation, manual validation, and PCK/RMSE metrics.

---

# Original SceneAligner usage

### Installation

```bash
conda create -n scenealigner python=3.11
conda activate scenealigner
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Optional, to render images of the 3D viewer without a browser (`--render`):

```bash
pip install playwright && playwright install chromium
```

### Demo

The example is the Friedrichswerder Church in Berlin from the [C3 dataset](https://c3po-correspondence.github.io/):
20 interior and 40 exterior photos, which share one floorplan.

```bash
python demo.py --images examples/S221/interior examples/S221/exterior --floorplan examples/S221/floorplan.jpg --output outputs/S221
```

Each directory is a photo collection, reconstructed and aligned to the floorplan independently; collections without visual overlap thus end up in a common frame. Collections of more than 150 photos are split into several reconstructions. For each reconstruction, the demo saves the floorplan-aligned 3D scene (`.npz`), the density map and its alignment with the reliable correspondences, and it draws the cameras on the floorplan (`cameras.png`). It then starts the 3D viewer at http://localhost:8080. With `--share`, the viewer is also served at a public viser share URL, valid for 24 hours.

```bash
python -m scenealigner.viewer outputs/S221                                # interactive viewer
python -m scenealigner.viewer outputs/S221 --render first_frame.png       # image of the first-frame view
python -m scenealigner.viewer outputs/S221 --render demo.png --angle 270  # image after a 270° turn of the turntable
```

![demo](./assets/demo.png)
> View of the example after a 270° turn of the viewer's turntable.

### Dataset

We use a clean subset of [C3](https://c3po-correspondence.github.io/). Its test split is listed in `data/c3/test.csv` and its train split in `train.csv` of our [dataset repository](https://huggingface.co/datasets/jhcho99/SceneAligner):

| Column | Description |
|---|---|
| `uid` | Identifier of the photo-floorplan pair in C3 |
| `scene_id` | `S<scene>-<I or E>-F<floorplan>`: interior (I) or exterior (E) photos of a scene, paired with a floorplan |
| `chunk_idx` | Test only: reconstruction the photo belongs to (scenes of more than 150 photos are split) |
| `scene_name`, `plan_path`, `photo_path` | As in C3; paths are relative to `<C3>/visual/<scene_name>/` |
| `type` | `interior` or `exterior` |

Download [C3](https://huggingface.co/datasets/kwhuang/C3) (427 GB) and extract its archives (the evaluation only needs `geometric/geometric_test.tar.gz` and the `visual/` archives of the test scenes, 58 GB):

```bash
hf download kwhuang/C3 --repo-type dataset --local-dir <C3>
(cd <C3>/geometric && for f in *.tar.gz; do tar -xzf "$f"; done)
(cd <C3>/visual && for f in *.tar.gz; do tar -xzf "$f"; done)
```

The dataset repository (52 GB) also holds our cached test data: the π³ reconstructions of the test photos (with the scene gravity from GeoCalib), their density maps, and the GeoCalib gravity of each photo:

```bash
hf download jhcho99/SceneAligner --repo-type dataset --local-dir <cache>
```

### Evaluation

On our cached reconstructions, which reproduces Tables 1 and 2 of the paper up to small numerical differences between GPUs:

```bash
python evaluate_c3.py --c3_root <C3> --recon_cache <cache>/test/reconstructions                               # Ours
python evaluate_c3.py --c3_root <C3> --recon_cache <cache>/test/reconstructions --checkpoint_dir pre-trained  # pretrained DINOv3
```

End to end from the photos, with the public π³ weights of MegaDepth-X; the numbers may differ slightly:

```bash
python evaluate_c3.py --c3_root <C3>
```

### Training

The training data are density maps of π³ and VGGT reconstructions of the C3 train split, of photo collections and of single photos, with correspondences derived from the C3 annotations. VGGT is only needed for the second command:

```bash
pip install einops && pip install --no-deps git+https://github.com/facebookresearch/vggt.git@a288dd0f14786c93483e45524328726ab7b1b4ce
```

```bash
python prepare_c3.py --c3_root <C3> --train_csv <cache>/train.csv --output <data>                 # π³, photo collections
python prepare_c3.py --c3_root <C3> --train_csv <cache>/train.csv --output <data> --model vggt    # VGGT, photo collections
python prepare_c3.py --c3_root <C3> --train_csv <cache>/train.csv --output <data> --single_view   # π³, single photos
python train.py --data <data> --output <run>
python evaluate_c3.py --c3_root <C3> --recon_cache <cache>/test/reconstructions --checkpoint_dir <run>
```

Each `prepare_c3.py` command goes through five confidence thresholds, which `--conf` can split over several runs.

### Structured3D

Single-view localization on [Structured3D](https://structured3d-dataset.org/) (Table 3) uses its perspective images (`full`) and annotations, extracted to `<S3D>/scene_*`. Structured3D is a synthetic indoor dataset, so its views are reconstructed with the original π³ weights rather than those fine-tuned on Internet photos by MegaDepth-X. The floorplans are drawn from `annotation_3d.json` at 1 cm per pixel: walls in black, rooms in white, doors and windows closed.

```bash
python evaluate_s3d.py --s3d_root <S3D>
```

The released weights were trained for 20 epochs instead of 10, as we observed that training longer leads to a higher accuracy than reported in Table 3:

| Recall (%) | Pos@0.1m | Pos@0.5m | Pos@1.0m | Ang&Pos@(30,1m) |
|---|---|---|---|---|
| Table 3 | 3.5 | 37.5 | 53.8 | 51.6 |
| Released weights | 4.7 | 44.3 | 59.7 | 58.0 |


Training: every view of the train scenes gives two samples, a density map of its π³ reconstruction and one of its ground-truth depth map.

```bash
python prepare_s3d.py --s3d_root <S3D> --output <s3d_data>
python train.py --data <s3d_data> --output <s3d_run> --epochs 20 --resolutions 512 --min_points 1000
python evaluate_s3d.py --s3d_root <S3D> --checkpoint_dir <s3d_run>
```

## License
Our additions are released under the same [MIT License](LICENSE) as the original code. The models and data used keep their own licenses, listed in [THIRD_PARTY.md](THIRD_PARTY.md); the π³ weights are for non-commercial use only.

## Citation
If you build on SceneAligner, please cite the original paper:

````BibTeX
@inproceedings{cho2026scenealigner,
  title={SceneAligner: 3D-Grounded Floorplan Localization in the Wild},
  author={Junhyeong Cho and Ruojin Cai and Hadar Averbuch-Elor},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
````
