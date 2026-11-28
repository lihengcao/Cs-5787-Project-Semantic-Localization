"""Before-vs-After presentation demo: mine top semantic wins on Structured3D and render 2D + 3D panels.

    python demo_comparison.py --s3d_root <S3D> --checkpoint_dir <run> \
        --recon_cache <recon_cache> --photo_sem_source sam3 --sam3_cache <sam3_cache> \
        --scenes 3250 3275 --top_k 5 --render_3d --output outputs/demo_comparison
"""
from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from typing import Any

import cv2
import matplotlib
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from evaluate_s3d import _load_cached_recon, _save_cached_recon, _view_recon_cache_path, _view_seed, pose_errors
from scenealigner import structured3d as s3d
from scenealigner import viewer
from scenealigner.evaluation import get_camera_center_on_density_px
from scenealigner.inference import (
    S3D_MODEL_REPO,
    AlignmentDict,
    AlignmentFailureError,
    PoseAlignment,
    ProjParams,
    SemanticAdapter,
    SemanticMapInput,
    SemMode,
    align_to_floorplan,
    get_floorplan_aligned_scene,
    load_model,
    load_semantic_adapter,
    reconstruct_projection_geometry,
)
from scenealigner.preprocess import ReconstructionDict, load_and_preprocess_images, load_models, reconstruct
from scenealigner.sam3 import (
    DEFAULT_SAM3_MODEL,
    DEFAULT_SAM3_SCORE_THR,
    Sam3Segmenter,
    combine_recon_and_photo_conf,
    load_view_sam3_semantics,
    resolve_sam3_concepts,
    sam3_cache_preset_key,
    view_sam3_cache_prefix,
)
from scenealigner.semantics import DEFAULT_CLIP_MODEL, ClipTextEncoder, project_posed_semantics
from scenealigner.visualization import draw_alignment, draw_camera_frustum

GT_COLOR = (34, 160, 74)       # green
BEFORE_COLOR = (214, 48, 49)   # red
AFTER_COLOR = (30, 120, 220)   # blue


def populate_preprocessed_images(recon: ReconstructionDict, rgb_path: str) -> ReconstructionDict:
    """Ensure cached recon has (1, 518, 518, 3) uint8 RGB and image_sizes for colored 3D point clouds."""
    pre = recon.get("preprocessed_images")
    if isinstance(pre, np.ndarray) and pre.ndim == 4 and pre.shape[0] > 0 and pre.shape[1] > 0:
        return recon
    tensor, image_sizes = load_and_preprocess_images([rgb_path], target_size=518, mode="pad")
    rgb_u8 = np.clip(np.round(tensor.permute(0, 2, 3, 1).cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
    out = dict(recon)
    out["preprocessed_images"] = rgb_u8
    out["image_sizes"] = np.asarray(image_sizes, dtype=np.int64)
    return out  # type: ignore[return-value]


def colorize_photo_overlay(
    rgb_path: str,
    sem_idx: NDArray[np.uint8],
    labels: Sequence[str],
    *,
    alpha: float = 0.45,
) -> Image.Image:
    """Blend 518x518 padded RGB view with colorized semantic masks on labeled pixels."""
    tensor, _ = load_and_preprocess_images([rgb_path], target_size=sem_idx.shape[0], mode="pad")
    rgb = np.clip(np.round(tensor[0].permute(1, 2, 0).cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
    mask_rgb = np.array(s3d.colorize_semantic_floorplan(sem_idx, labels), dtype=np.uint8)
    labeled = (sem_idx > 0)[..., None]
    blended = np.where(
        labeled,
        np.clip(np.round((1.0 - alpha) * rgb + alpha * mask_rgb), 0, 255).astype(np.uint8),
        rgb,
    )
    return Image.fromarray(blended)


def colorize_reliability_map(sem_rel: NDArray[np.float32]) -> Image.Image:
    """Render top-down semantic reliability in [0, 1] using a magma heatmap (white on empty cells)."""
    rel = np.clip(np.asarray(sem_rel, dtype=np.float32), 0.0, 1.0)
    cmap = plt.get_cmap("magma")
    rgba = cmap(rel)
    rgb = np.round(rgba[..., :3] * 255.0).astype(np.uint8)
    rgb[rel <= 1e-6] = 255
    return Image.fromarray(rgb)


def draw_pose_comparison(
    density_img: Image.Image,
    plan_img: Image.Image,
    M_pred: NDArray[np.floating[Any]],
    src_px: NDArray[np.floating[Any]],
    *,
    recon: ReconstructionDict,
    proj_params: ProjParams,
    plan_params: s3d.PlanParams,
    view_dir: str,
    pred_color: tuple[int, int, int],
) -> NDArray[np.uint8]:
    """Render warped density alignment, correspondences, green GT frustum, and predicted frustum."""
    den_rgb = np.array(density_img.convert("RGB"), dtype=np.uint8)
    plan_rgb = np.array(plan_img.convert("RGB"), dtype=np.uint8)
    canvas = draw_alignment(den_rgb, plan_rgb, M_pred, src_px)

    eye, forward = s3d.load_camera(view_dir)[:2]
    gt_center = np.asarray(s3d.world_to_plan(eye, plan_params), dtype=np.float64)
    gt_fwd = np.asarray(forward[:2] * (1.0, -1.0), dtype=np.float64)
    canvas = draw_camera_frustum(canvas, gt_center, gt_fwd, GT_COLOR, length=28, width=16)

    pred_den_center = get_camera_center_on_density_px(recon["extrinsics"], proj_params)[0]
    pred_center = M_pred @ np.array([pred_den_center[0], pred_den_center[1], 1.0], dtype=np.float64)
    fwd_ground = proj_params["R_rect"] @ (recon["extrinsics"][0, :3, :3] @ np.array([0.0, 0.0, 1.0]))
    pred_fwd = M_pred[:2, :2] @ np.array([fwd_ground[0], -fwd_ground[2]], dtype=np.float64)
    canvas = draw_camera_frustum(canvas, pred_center, pred_fwd, pred_color, length=28, width=16)
    return canvas


def select_top_comparisons(
    records: Sequence[dict[str, Any]],
    *,
    compare_mode: str = "consensus",
    top_k: int = 6,
    min_improvement_m: float = 0.5,
    max_after_err_m: float = 0.5,
    sort_mode: str = "wins",
) -> list[dict[str, Any]]:
    """Rank views by largest error drop (wins) or error increase (regressions) between none and compare_mode."""
    if sort_mode not in ("wins", "regressions"):
        raise ValueError(f"sort_mode must be 'wins' or 'regressions', got {sort_mode!r}")

    scored: list[dict[str, Any]] = []
    for rec in records:
        t_none = float(rec["modes"]["none"]["t_err"])
        t_after = float(rec["modes"][compare_mode]["t_err"])
        if not (np.isfinite(t_none) and np.isfinite(t_after)):
            continue
        item = dict(rec)
        item["improvement_m"] = t_none - t_after
        item["after_t_err_m"] = t_after
        item["regression_m"] = t_after - t_none
        item["before_t_err_m"] = t_none
        scored.append(item)

    if sort_mode == "wins":
        scored.sort(key=lambda r: (r["improvement_m"], -r["after_t_err_m"]), reverse=True)
        strict = [
            r
            for r in scored
            if r["improvement_m"] >= min_improvement_m and r["after_t_err_m"] <= max_after_err_m
        ]
        fallback_cond = lambda r: r["improvement_m"] > 0.0
    else:
        scored.sort(key=lambda r: (r["regression_m"], -r["before_t_err_m"]), reverse=True)
        strict = [
            r
            for r in scored
            if r["regression_m"] >= min_improvement_m and r["before_t_err_m"] <= max_after_err_m
        ]
        fallback_cond = lambda r: r["regression_m"] > 0.0

    if len(strict) >= top_k:
        return strict[:top_k]
    chosen = list(strict)
    seen = {(r["scene"], r["view_idx"]) for r in chosen}
    for r in scored:
        if len(chosen) >= top_k:
            break
        key = (r["scene"], r["view_idx"])
        if key not in seen and fallback_cond(r):
            chosen.append(r)
            seen.add(key)
    return chosen


def _summarize_scan_metrics(
    records: Sequence[dict[str, Any]],
    modes: Sequence[str],
    compare_mode: str,
) -> dict[str, Any]:
    """Compute per-mode Recall % and >=0.5m win/regression counts over scanned views."""
    n = len(records)
    per_mode: dict[str, dict[str, float]] = {}
    for m in modes:
        if n == 0:
            per_mode[m] = {"Pos@0.1m": 0.0, "Pos@0.5m": 0.0, "Pos@1.0m": 0.0, "Ang&Pos@(30,1m)": 0.0}
            continue
        t_errs = np.array([float(r["modes"][m]["t_err"]) for r in records], dtype=np.float64)
        r_errs = np.array([float(r["modes"][m]["r_err"]) for r in records], dtype=np.float64)
        per_mode[m] = {
            "Pos@0.1m": float(np.mean(t_errs < 0.1) * 100.0),
            "Pos@0.5m": float(np.mean(t_errs < 0.5) * 100.0),
            "Pos@1.0m": float(np.mean(t_errs < 1.0) * 100.0),
            "Ang&Pos@(30,1m)": float(np.mean((t_errs < 1.0) & (r_errs < 30.0)) * 100.0),
        }

    wins_05 = 0
    regressions_05 = 0
    for r in records:
        t_none = float(r["modes"]["none"]["t_err"])
        t_after = float(r["modes"][compare_mode]["t_err"])
        if not (np.isfinite(t_none) and np.isfinite(t_after)):
            continue
        if t_none - t_after >= 0.5:
            wins_05 += 1
        elif t_after - t_none >= 0.5:
            regressions_05 += 1

    return {
        "scanned_views": n,
        "modes": per_mode,
        "compare_mode": compare_mode,
        "improved_ge_0.5m": wins_05,
        "worsened_ge_0.5m": regressions_05,
    }


def render_2d_comparison_panel(
    out_dir: str,
    *,
    rgb_path: str,
    photo_sem_idx: NDArray[np.uint8],
    photo_labels: Sequence[str],
    floorplan_sem_img: Image.Image,
    density_sem_img: Image.Image,
    density_rel_img: Image.Image,
    before_img: NDArray[np.uint8],
    after_img: NDArray[np.uint8],
    scene: int,
    view_tag: str,
    compare_mode: str,
    before_err: tuple[float, float],
    after_err: tuple[float, float],
) -> str:
    """Save individual stage PNGs and a slide-ready 2x3 comparison composite panel_2d.png."""
    os.makedirs(out_dir, exist_ok=True)
    with Image.open(rgb_path) as raw_im:
        raw_im.convert("RGB").save(os.path.join(out_dir, "photo.png"))
    photo_sem_img = colorize_photo_overlay(rgb_path, photo_sem_idx, photo_labels)
    photo_sem_img.save(os.path.join(out_dir, "photo_sem.png"))
    floorplan_sem_img.save(os.path.join(out_dir, "floorplan_sem.png"))
    density_sem_img.save(os.path.join(out_dir, "density_sem.png"))
    density_rel_img.save(os.path.join(out_dir, "density_rel.png"))
    Image.fromarray(before_img).save(os.path.join(out_dir, "before_alignment.png"))
    Image.fromarray(after_img).save(os.path.join(out_dir, "after_alignment.png"))

    fig, axes = plt.subplots(2, 3, figsize=(15, 10), dpi=180)
    panels = [
        (axes[0, 0], np.array(photo_sem_img), f"Input Photo + Masks ({', '.join(photo_labels[:5])})"),
        (axes[0, 1], np.array(density_sem_img), "Top-Down Projected Semantics"),
        (axes[0, 2], np.array(density_rel_img), "Semantic Reliability Map (rel)"),
        (axes[1, 0], np.array(floorplan_sem_img), "Semantic Floorplan (wall/door/window)"),
        (
            axes[1, 1],
            before_img,
            f"BEFORE: Base SceneAligner (none)\nErr: {before_err[0]:.2f} m, {before_err[1]:.1f}°  (Red=Pred, Green=GT)",
        ),
        (
            axes[1, 2],
            after_img,
            f"AFTER: Semantic-Aware ({compare_mode})\nErr: {after_err[0]:.2f} m, {after_err[1]:.1f}°  (Blue=Pred, Green=GT)",
        ),
    ]
    for ax, img_arr, title in panels:
        ax.imshow(img_arr)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    delta_m = before_err[0] - after_err[0]
    delta_label = (
        f"Position Error Improved by {delta_m:+.2f} m"
        if delta_m >= 0.0
        else f"Position Error Worsened by {-delta_m:.2f} m"
    )
    fig.suptitle(
        f"Structured3D scene_{scene:05d} ({view_tag})  |  {delta_label}",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    panel_path = os.path.join(out_dir, "panel_2d.png")
    fig.savefig(panel_path, dpi=180)
    plt.close(fig)
    return panel_path


def render_3d_comparison(
    out_dir: str,
    *,
    recon: ReconstructionDict,
    rgb_path: str,
    plan_img: Image.Image,
    before_alignment: AlignmentDict,
    after_alignment: AlignmentDict,
    compare_mode: str,
    before_err: tuple[float, float],
    after_err: tuple[float, float],
    angle: float = 0.0,
) -> str:
    """Save viser-ready before_3d/ & after_3d/ folders, render 3D screenshots, and compose panel_3d.png."""
    recon_rgb = populate_preprocessed_images(recon, rgb_path)
    plan_rgb = np.array(plan_img.convert("RGB"), dtype=np.uint8)
    rendered_paths: dict[str, str] = {}

    for label, aln, color in (
        ("before_3d", before_alignment, BEFORE_COLOR),
        ("after_3d", after_alignment, AFTER_COLOR),
    ):
        sub_dir = os.path.join(out_dir, label)
        os.makedirs(sub_dir, exist_ok=True)
        plan_img.convert("RGB").save(os.path.join(sub_dir, "floorplan.png"))
        scene = get_floorplan_aligned_scene(recon_rgb, aln)
        scene["thumbnails"] = recon_rgb["preprocessed_images"][:, ::4, ::4]
        scene["image_sizes"] = recon_rgb["image_sizes"]
        scene["color"] = np.array(color)
        np.savez_compressed(os.path.join(sub_dir, "view.npz"), **scene)  # type: ignore[arg-type]

        shot_path = os.path.join(out_dir, f"{label}.png")
        server = viewer.show({"view": scene}, plan_rgb, port=0)
        try:
            viewer.render(server, shot_path, angle=angle)
        finally:
            if hasattr(server, "stop"):
                server.stop()
        rendered_paths[label] = shot_path

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=160)
    for ax, key, title in (
        (
            axes[0],
            "before_3d",
            f"BEFORE: Base SceneAligner (none)\nErr: {before_err[0]:.2f} m, {before_err[1]:.1f}°",
        ),
        (
            axes[1],
            "after_3d",
            f"AFTER: Semantic-Aware ({compare_mode})\nErr: {after_err[0]:.2f} m, {after_err[1]:.1f}°",
        ),
    ):
        with Image.open(rendered_paths[key]) as im:
            ax.imshow(np.array(im.convert("RGB")))
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")
    fig.tight_layout()
    panel_3d_path = os.path.join(out_dir, "panel_3d.png")
    fig.savefig(panel_3d_path, dpi=160)
    plt.close(fig)
    return panel_3d_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Before-vs-After semantic localization demo panels.")
    parser.add_argument("--s3d_root", required=True, help="Structured3D dataset directory containing scene_*")
    parser.add_argument("--checkpoint_dir", default=S3D_MODEL_REPO, help="LoRA checkpoint dir or HF repo")
    parser.add_argument("--semantic_adapter", default=None, help="path/dir for semantic_adapter.pt")
    parser.add_argument("--dinov3_weights", default=None, help="optional local DINOv3 weights")
    parser.add_argument("--recon_cache", default=None, help="directory of cached float32 Pi3 reconstructions")
    parser.add_argument("--photo_sem_source", choices=["sam3", "gt"], default="sam3")
    parser.add_argument("--sam3_model", default=DEFAULT_SAM3_MODEL)
    parser.add_argument("--sam3_score_thr", type=float, default=DEFAULT_SAM3_SCORE_THR)
    parser.add_argument("--sam3_cache", default=None)
    parser.add_argument("--sam3_concepts", nargs="+", default=None)
    parser.add_argument("--structural_photo_semantics", action="store_true")
    parser.add_argument("--include_rooms", action="store_true")
    parser.add_argument("--clip_model", default=DEFAULT_CLIP_MODEL)
    parser.add_argument("--lambda_sem", type=float, default=None)
    parser.add_argument("--scenes", type=int, nargs=2, default=[3250, 3275], help="half-open test scene range")
    parser.add_argument("--scene_ids", type=int, nargs="+", default=None, help="optional explicit scene IDs")
    parser.add_argument("--compare_mode", choices=["consensus", "uniform"], default="consensus")
    parser.add_argument("--sort", choices=["wins", "regressions", "both"], default="wins")
    parser.add_argument("--top_k", type=int, default=6)
    parser.add_argument("--min_improvement_m", type=float, default=0.5)
    parser.add_argument("--max_after_err_m", type=float, default=0.5)
    parser.add_argument("--render_3d", action="store_true", help="also render 3D viser before/after screenshots")
    parser.add_argument("--angle", type=float, default=0.0, help="3D viewer turntable angle in degrees")
    parser.add_argument("--output", default="outputs/demo_comparison")
    args = parser.parse_args()

    if args.top_k <= 0:
        raise ValueError(f"--top_k must be positive, got {args.top_k}")
    if not (0.0 <= args.sam3_score_thr <= 1.0):
        raise ValueError(f"--sam3_score_thr must lie in [0, 1], got {args.sam3_score_thr}")

    import torch

    os.makedirs(args.output, exist_ok=True)
    recon_models: tuple[Any, Any] | None = load_models(recon_model="pi3-original") if args.recon_cache is None else None
    model = load_model(args.checkpoint_dir, args.dinov3_weights)
    fallback_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = next(model.parameters()).device if hasattr(model, "parameters") else fallback_dev
    except StopIteration:
        device = fallback_dev
    adapter_src = args.semantic_adapter or args.checkpoint_dir
    semantic_adapter, saved_lambda = load_semantic_adapter(adapter_src, device=device)
    semantic_adapter.eval()
    eff_lambda = float(args.lambda_sem) if args.lambda_sem is not None else (saved_lambda if saved_lambda and saved_lambda > 0 else 0.5)
    text_encoder = ClipTextEncoder(args.clip_model)

    allowed = s3d.STRUCTURAL_PHOTO_LABELS if args.structural_photo_semantics else None
    sam3_concepts = resolve_sam3_concepts(structural_only=args.structural_photo_semantics, concepts=args.sam3_concepts)
    sam3_preset = sam3_cache_preset_key(sam3_concepts, model_name=args.sam3_model, score_thr=args.sam3_score_thr)
    sam3_segmenter: Sam3Segmenter | None = None

    def _get_sam3() -> Sam3Segmenter:
        nonlocal sam3_segmenter
        if sam3_segmenter is None:
            sam3_segmenter = Sam3Segmenter(model_name=args.sam3_model, score_thr=args.sam3_score_thr)
        return sam3_segmenter

    scene_list = list(args.scene_ids) if args.scene_ids else list(range(args.scenes[0], args.scenes[1]))
    modes: tuple[SemMode, ...] = ("none", "uniform", "consensus")
    records: list[dict[str, Any]] = []

    def _load_view_bundle(scene: int, scene_dir: str, view_dir: str) -> tuple[
        ReconstructionDict,
        NDArray[np.uint8],
        NDArray[np.float16],
        NDArray[np.float32] | None,
        list[str],
    ]:
        recon: ReconstructionDict | None = None
        cache_path: str | None = None
        if args.recon_cache:
            cache_path = _view_recon_cache_path(args.recon_cache, scene, scene_dir, view_dir)
            recon = _load_cached_recon(cache_path)
        if recon is None:
            nonlocal recon_models
            if recon_models is None:
                recon_models = load_models(recon_model="pi3-original")
            recon = reconstruct([os.path.join(view_dir, "rgb_rawlight.png")], recon_models[0], recon_models[1])
            if cache_path is not None:
                _save_cached_recon(cache_path, recon)
        if args.photo_sem_source == "sam3":
            sam3_prefix = (
                view_sam3_cache_prefix(args.sam3_cache, scene, scene_dir, view_dir, sam3_preset)
                if args.sam3_cache
                else None
            )
            p_idx, p_pal, p_conf, p_lbls = load_view_sam3_semantics(
                view_dir,
                sam3_segmenter,
                text_encoder,
                concepts=sam3_concepts,
                cache_prefix=sam3_prefix,
                segmenter_factory=_get_sam3,
            )
            return recon, p_idx, p_pal, p_conf, p_lbls
        p_idx, p_pal, p_lbls = s3d.load_view_gt_semantics(view_dir, text_encoder=text_encoder, allowed_labels=allowed)
        return recon, p_idx, p_pal, None, p_lbls

    for scene in tqdm(scene_list, desc="scanning scenes for demo"):
        scene_dir = os.path.join(args.s3d_root, f"scene_{scene:05d}")
        if not os.path.isdir(scene_dir):
            continue
        plan_img, plan_params = s3d.load_floorplan(scene_dir)
        plan_sem_idx, plan_palette, _ = s3d.load_semantic_floorplan(
            scene_dir, text_encoder=text_encoder, include_rooms=args.include_rooms, plan_params=plan_params
        )
        plan_sem: SemanticMapInput = (plan_sem_idx, plan_palette, None)
        views = s3d.list_views(scene_dir)
        for vi, view_dir in enumerate(views):
            recon, p_idx, p_pal, p_conf, _ = _load_view_bundle(scene, scene_dir, view_dir)
            conf_grid = combine_recon_and_photo_conf(recon["conf"], p_conf) if p_conf is not None else recon["conf"]
            p_idx_in = p_idx[None, ...] if p_idx.ndim == 2 and conf_grid.ndim == 3 else p_idx
            photo_sem: SemanticMapInput = (p_idx_in, p_pal, conf_grid)

            mode_errs: dict[str, dict[str, float]] = {}
            for m in modes:
                seed = _view_seed(scene, vi)
                np.random.seed(seed)
                cv2.setRNGSeed(seed & 0x7FFFFFFF)
                aln: PoseAlignment
                try:
                    if m == "none":
                        aln = align_to_floorplan(recon, plan_img, model)
                    else:
                        aln = align_to_floorplan(
                            recon,
                            plan_img,
                            model,
                            sem_mode=m,
                            semantic_adapter=semantic_adapter,
                            photo_sem=photo_sem,
                            plan_sem=plan_sem,
                            lambda_sem=eff_lambda,
                        )
                except AlignmentFailureError:
                    proj_params = reconstruct_projection_geometry(
                        recon["points_cam0"], recon["conf"], recon["est_gravity_cam"]
                    )[0]
                    aln = {"proj_params": proj_params, "M": np.eye(2, 3)}
                t_err, r_err = pose_errors(recon, aln, plan_params, view_dir)
                mode_errs[m] = {"t_err": float(t_err), "r_err": float(r_err)}

            records.append(
                {
                    "scene": int(scene),
                    "view_idx": int(vi),
                    "view_dir": view_dir,
                    "modes": mode_errs,
                }
            )

    scan_metrics = _summarize_scan_metrics(records, modes, args.compare_mode)

    def _render_group(selected_recs: Sequence[dict[str, Any]], group_out: str) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        for rank, rec in enumerate(selected_recs, start=1):
            scene = int(rec["scene"])
            vi = int(rec["view_idx"])
            view_dir = str(rec["view_dir"])
            scene_dir = os.path.join(args.s3d_root, f"scene_{scene:05d}")
            room_id, pos_id = view_dir.split(os.sep)[-4], view_dir.split(os.sep)[-1]
            view_tag = f"r{room_id}_p{pos_id}"
            item_dir = os.path.join(group_out, f"rank_{rank:02d}_scene_{scene:05d}_{view_tag}")

            plan_img, plan_params = s3d.load_floorplan(scene_dir)
            plan_sem_idx, plan_palette, plan_labels = s3d.load_semantic_floorplan(
                scene_dir, text_encoder=text_encoder, include_rooms=args.include_rooms, plan_params=plan_params
            )
            plan_sem = (plan_sem_idx, plan_palette, None)
            recon, p_idx, p_pal, p_conf, p_lbls = _load_view_bundle(scene, scene_dir, view_dir)
            conf_grid = combine_recon_and_photo_conf(recon["conf"], p_conf) if p_conf is not None else recon["conf"]
            p_idx_in = p_idx[None, ...] if p_idx.ndim == 2 and conf_grid.ndim == 3 else p_idx
            photo_sem = (p_idx_in, p_pal, conf_grid)

            seed = _view_seed(scene, vi)
            try:
                np.random.seed(seed)
                cv2.setRNGSeed(seed & 0x7FFFFFFF)
                before_aln = align_to_floorplan(recon, plan_img, model)

                np.random.seed(seed)
                cv2.setRNGSeed(seed & 0x7FFFFFFF)
                after_aln = align_to_floorplan(
                    recon,
                    plan_img,
                    model,
                    sem_mode=args.compare_mode,
                    semantic_adapter=semantic_adapter,
                    photo_sem=photo_sem,
                    plan_sem=plan_sem,
                    lambda_sem=eff_lambda,
                )
            except AlignmentFailureError as exc:
                print(f"[warn] Skipping scene_{scene:05d} ({view_tag}) during rendering ({exc}).")
                continue

            proj_params, points, mask = reconstruct_projection_geometry(
                recon["points_cam0"], recon["conf"], recon["est_gravity_cam"]
            )
            den_idx, den_rel, _, den_lbls = project_posed_semantics(
                points,
                mask,
                p_idx_in,
                p_pal,
                proj_params,
                conf_grid=conf_grid,
                training_rounding=False,
                labels=p_lbls,
            )

            before_err = pose_errors(recon, before_aln, plan_params, view_dir)
            after_err = pose_errors(recon, after_aln, plan_params, view_dir)
            before_canvas = draw_pose_comparison(
                before_aln["density_img"],
                plan_img,
                before_aln["M"],
                before_aln["src_px"],
                recon=recon,
                proj_params=before_aln["proj_params"],
                plan_params=plan_params,
                view_dir=view_dir,
                pred_color=BEFORE_COLOR,
            )
            after_canvas = draw_pose_comparison(
                after_aln["density_img"],
                plan_img,
                after_aln["M"],
                after_aln["src_px"],
                recon=recon,
                proj_params=after_aln["proj_params"],
                plan_params=plan_params,
                view_dir=view_dir,
                pred_color=AFTER_COLOR,
            )

            rgb_path = os.path.join(view_dir, "rgb_rawlight.png")
            panel_2d = render_2d_comparison_panel(
                item_dir,
                rgb_path=rgb_path,
                photo_sem_idx=p_idx,
                photo_labels=p_lbls,
                floorplan_sem_img=s3d.colorize_semantic_floorplan(plan_sem_idx, plan_labels),
                density_sem_img=s3d.colorize_semantic_floorplan(den_idx, den_lbls),
                density_rel_img=colorize_reliability_map(den_rel),
                before_img=before_canvas,
                after_img=after_canvas,
                scene=scene,
                view_tag=view_tag,
                compare_mode=args.compare_mode,
                before_err=before_err,
                after_err=after_err,
            )
            panel_3d: str | None = None
            if args.render_3d:
                panel_3d = render_3d_comparison(
                    item_dir,
                    recon=recon,
                    rgb_path=rgb_path,
                    plan_img=plan_img,
                    before_alignment=before_aln,
                    after_alignment=after_aln,
                    compare_mode=args.compare_mode,
                    before_err=before_err,
                    after_err=after_err,
                    angle=args.angle,
                )

            meta = {
                "rank": rank,
                "scene": scene,
                "view_idx": vi,
                "view_tag": view_tag,
                "view_dir": view_dir,
                "compare_mode": args.compare_mode,
                "before_err": {"t_err_m": before_err[0], "r_err_deg": before_err[1]},
                "after_err": {"t_err_m": after_err[0], "r_err_deg": after_err[1]},
                "improvement_m": before_err[0] - after_err[0],
                "modes": rec["modes"],
                "panel_2d": panel_2d,
                "panel_3d": panel_3d,
            }
            with open(os.path.join(item_dir, "metadata.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            entries.append(meta)
        return entries

    wins_entries: list[dict[str, Any]] = []
    reg_entries: list[dict[str, Any]] = []
    if args.sort == "both":
        wins_recs = select_top_comparisons(
            records,
            compare_mode=args.compare_mode,
            top_k=args.top_k,
            min_improvement_m=args.min_improvement_m,
            max_after_err_m=args.max_after_err_m,
            sort_mode="wins",
        )
        reg_recs = select_top_comparisons(
            records,
            compare_mode=args.compare_mode,
            top_k=args.top_k,
            min_improvement_m=args.min_improvement_m,
            max_after_err_m=args.max_after_err_m,
            sort_mode="regressions",
        )
        wins_entries = _render_group(wins_recs, os.path.join(args.output, "wins"))
        reg_entries = _render_group(reg_recs, os.path.join(args.output, "regressions"))
        rendered_entries = wins_entries
    else:
        selected = select_top_comparisons(
            records,
            compare_mode=args.compare_mode,
            top_k=args.top_k,
            min_improvement_m=args.min_improvement_m,
            max_after_err_m=args.max_after_err_m,
            sort_mode=args.sort,
        )
        rendered_entries = _render_group(selected, args.output)

    summary: dict[str, Any] = {
        "checkpoint_dir": args.checkpoint_dir,
        "photo_sem_source": args.photo_sem_source,
        "compare_mode": args.compare_mode,
        "sort": args.sort,
        "lambda_sem": eff_lambda,
        "scanned_views": len(records),
        "scan_metrics": scan_metrics,
        "selected": rendered_entries,
    }
    if args.sort == "both":
        summary["wins"] = wins_entries
        summary["regressions"] = reg_entries
    with open(os.path.join(args.output, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nScan summary ({scan_metrics['scanned_views']} views, lambda_sem={eff_lambda:g}, "
        f"{args.compare_mode} vs none: +{scan_metrics['improved_ge_0.5m']} improved >=0.5m, "
        f"-{scan_metrics['worsened_ge_0.5m']} worsened >=0.5m):"
    )
    for m_name, m_vals in scan_metrics["modes"].items():
        print(
            f"  {m_name:<10s} | Pos@0.1m={m_vals['Pos@0.1m']:5.2f}  "
            f"Pos@0.5m={m_vals['Pos@0.5m']:5.2f}  Pos@1.0m={m_vals['Pos@1.0m']:5.2f}  "
            f"Ang&Pos={m_vals['Ang&Pos@(30,1m)']:5.2f}"
        )

    def _print_group(label: str, entries: Sequence[dict[str, Any]]) -> None:
        print(f"\nGenerated {len(entries)} before/after demos ({label}) in {args.output}:")
        for entry in entries:
            b, a = entry["before_err"], entry["after_err"]
            print(
                f"  #{entry['rank']:02d} scene_{entry['scene']:05d} ({entry['view_tag']}): "
                f"none={b['t_err_m']:.2f}m/{b['r_err_deg']:.1f}° -> "
                f"{args.compare_mode}={a['t_err_m']:.2f}m/{a['r_err_deg']:.1f}° "
                f"(Δ={entry['improvement_m']:+.2f}m)"
            )

    if args.sort == "both":
        _print_group("wins", wins_entries)
        _print_group("regressions", reg_entries)
    else:
        _print_group(f"sort={args.sort}", rendered_entries)


if __name__ == "__main__":
    main()
