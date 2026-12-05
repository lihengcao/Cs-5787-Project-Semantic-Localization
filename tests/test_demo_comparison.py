"""Offline unit tests for demo_comparison.py and runners/colab_demo.ipynb."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import pytest

import demo_comparison
from scenealigner import structured3d as s3d

REPO_ROOT = Path(__file__).resolve().parent.parent


class _OrthoTextEncoder:
    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def encode_palette(self, labels: list[str] | tuple[str, ...]) -> np.ndarray:
        pal = np.zeros((len(labels) + 1, self.dim), dtype=np.float32)
        for idx, _ in enumerate(labels, start=1):
            pal[idx, (idx - 1) % self.dim] = 1.0
        return pal.astype(np.float16)


def test_populate_preprocessed_images_and_overlays(tmp_path: Path) -> None:
    rgb_path = tmp_path / "rgb_rawlight.png"
    Image.new("RGB", (128, 64), (100, 150, 200)).save(rgb_path)

    cached_recon: dict[str, Any] = {
        "points_cam0": np.zeros((1, 518, 518, 3), dtype=np.float32),
        "conf": np.ones((1, 518, 518), dtype=np.float32),
        "extrinsics": np.eye(4, dtype=np.float32)[None, ...],
        "est_gravity_cam": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "preprocessed_images": np.empty((0, 0, 0, 3), dtype=np.uint8),
        "image_sizes": np.empty((0, 2), dtype=np.int64),
    }
    filled = demo_comparison.populate_preprocessed_images(cached_recon, str(rgb_path))  # type: ignore[arg-type]
    assert filled["preprocessed_images"].shape == (1, 518, 518, 3)
    assert filled["preprocessed_images"].dtype == np.uint8
    assert filled["image_sizes"].shape == (1, 2)

    sem_idx = np.zeros((518, 518), dtype=np.uint8)
    sem_idx[150:350, 150:350] = 1
    overlay = demo_comparison.colorize_photo_overlay(str(rgb_path), sem_idx, ["door"])
    assert overlay.size == (518, 518)

    rel = np.zeros((512, 512), dtype=np.float32)
    rel[100:200, 100:200] = 0.85
    rel_img = demo_comparison.colorize_reliability_map(rel)
    assert rel_img.size == (512, 512)


def test_select_top_comparisons_ranking_and_fallback() -> None:
    records = [
        {"scene": 3250, "view_idx": 0, "modes": {"none": {"t_err": 3.0, "r_err": 90.0}, "consensus": {"t_err": 0.2, "r_err": 5.0}}},
        {"scene": 3250, "view_idx": 1, "modes": {"none": {"t_err": 0.3, "r_err": 5.0}, "consensus": {"t_err": 0.25, "r_err": 4.0}}},
        {"scene": 3251, "view_idx": 0, "modes": {"none": {"t_err": 2.0, "r_err": 40.0}, "consensus": {"t_err": 0.6, "r_err": 8.0}}},
        {"scene": 3252, "view_idx": 0, "modes": {"none": {"t_err": 0.4, "r_err": 5.0}, "consensus": {"t_err": 1.2, "r_err": 20.0}}},
    ]
    top = demo_comparison.select_top_comparisons(records, compare_mode="consensus", top_k=2, min_improvement_m=0.5, max_after_err_m=0.5)
    assert len(top) == 2
    assert (top[0]["scene"], top[0]["view_idx"]) == (3250, 0)
    assert (top[1]["scene"], top[1]["view_idx"]) == (3251, 0)

    regs = demo_comparison.select_top_comparisons(
        records,
        compare_mode="consensus",
        top_k=2,
        min_improvement_m=0.5,
        max_after_err_m=0.5,
        sort_mode="regressions",
    )
    assert len(regs) == 1
    assert (regs[0]["scene"], regs[0]["view_idx"]) == (3252, 0)
    assert regs[0]["regression_m"] == pytest.approx(0.8)

    with pytest.raises(ValueError, match="sort_mode"):
        demo_comparison.select_top_comparisons(records, sort_mode="invalid")


def test_demo_comparison_main_mocked_and_colab_demo_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enc = _OrthoTextEncoder()
    s3d_root = tmp_path / "s3d"
    view_dir = s3d_root / "scene_03250" / "2D_rendering" / "0" / "perspective" / "full" / "0"
    view_dir.mkdir(parents=True)
    Image.new("RGB", (64, 64), (180, 180, 180)).save(view_dir / "rgb_rawlight.png")
    (view_dir / "depth.png").write_bytes(b"")
    (view_dir / "camera_pose.txt").write_text("0 0 1500 1 0 0 0 0 1 0.5 0.5\n")

    h, w = 8, 8
    xx, yy = np.meshgrid(np.linspace(-2.0, 2.0, w), np.linspace(-2.0, 2.0, h))
    zz = np.linspace(0.5, 2.5, h * w).reshape(h, w)
    fake_recon: dict[str, Any] = {
        "points_cam0": np.stack([xx, zz, yy], axis=-1).astype(np.float32)[None, ...],
        "conf": np.linspace(1.0, 3.0, h * w, dtype=np.float32).reshape(1, h, w),
        "extrinsics": np.eye(4, dtype=np.float32)[None, ...],
        "est_gravity_cam": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "preprocessed_images": np.zeros((1, h, w, 3), dtype=np.uint8),
        "image_sizes": np.array([[h, w]], dtype=np.int64),
    }

    monkeypatch.setattr(s3d, "load_floorplan", lambda d: (Image.new("RGB", (512, 512), (255, 255, 255)), ((0.0, 0.0), 1.0, (0, 0))))
    monkeypatch.setattr(
        s3d,
        "load_semantic_floorplan",
        lambda d, text_encoder=None, include_rooms=False, plan_params=None: (
            np.ones((512, 512), dtype=np.uint8),
            enc.encode_palette(["wall"]),
            ["wall"],
        ),
    )
    monkeypatch.setattr(
        s3d,
        "load_view_gt_semantics",
        lambda vd, text_encoder=None, allowed_labels=None: (
            np.ones((h, w), dtype=np.uint8),
            enc.encode_palette(["wall"]),
            ["wall"],
        ),
    )
    monkeypatch.setattr(demo_comparison, "load_models", lambda recon_model="pi3-original": (object(), object()))
    monkeypatch.setattr(demo_comparison, "reconstruct", lambda imgs, m, g: fake_recon)
    monkeypatch.setattr(demo_comparison, "load_model", lambda ckpt, dino=None: object())
    monkeypatch.setattr(
        demo_comparison, "load_semantic_adapter", lambda src, device=None: (demo_comparison.SemanticAdapter(), 0.5)
    )
    monkeypatch.setattr(demo_comparison, "ClipTextEncoder", lambda *a, **kw: enc)

    def _fake_align(recon: Any, plan_img: Any, model: Any, **kwargs: Any) -> dict[str, Any]:
        mode = kwargs.get("sem_mode", "none")
        M = np.array([[1.0, 0.0, 50.0 if mode == "none" else 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        proj_params = demo_comparison.reconstruct_projection_geometry(
            recon["points_cam0"], recon["conf"], recon["est_gravity_cam"]
        )[0]
        return {
            "proj_params": proj_params,
            "density_img": Image.new("L", (512, 512), 200),
            "src_px": np.array([[100.0, 100.0], [200.0, 200.0]], dtype=np.float32),
            "dst_px": np.array([[100.0, 100.0], [200.0, 200.0]], dtype=np.float32),
            "M": M,
        }

    monkeypatch.setattr(demo_comparison, "align_to_floorplan", _fake_align)
    monkeypatch.setattr(
        demo_comparison,
        "pose_errors",
        lambda recon, aln, pp, vd: (2.5, 45.0) if float(aln["M"][0, 2]) > 10.0 else (0.15, 3.0),
    )

    out_dir = tmp_path / "demo_out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "demo_comparison.py",
            "--s3d_root",
            str(s3d_root),
            "--photo_sem_source",
            "gt",
            "--scenes",
            "3250",
            "3251",
            "--top_k",
            "1",
            "--output",
            str(out_dir),
        ],
    )
    demo_comparison.main()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["scanned_views"] == 1
    assert len(summary["selected"]) == 1
    assert Path(summary["selected"][0]["panel_2d"]).exists()
    assert (Path(summary["selected"][0]["panel_2d"]).parent / "before_alignment.png").exists()
    assert (Path(summary["selected"][0]["panel_2d"]).parent / "after_alignment.png").exists()

    out_dir_reg = tmp_path / "demo_out_reg"
    monkeypatch.setattr(
        demo_comparison,
        "pose_errors",
        lambda recon, aln, pp, vd: (0.2, 3.0) if float(aln["M"][0, 2]) > 10.0 else (2.4, 45.0),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "demo_comparison.py",
            "--s3d_root",
            str(s3d_root),
            "--photo_sem_source",
            "gt",
            "--scenes",
            "3250",
            "3251",
            "--sort",
            "regressions",
            "--top_k",
            "1",
            "--output",
            str(out_dir_reg),
        ],
    )
    demo_comparison.main()
    summary_reg = json.loads((out_dir_reg / "summary.json").read_text(encoding="utf-8"))
    assert summary_reg["sort"] == "regressions"
    assert summary_reg["scan_metrics"]["worsened_ge_0.5m"] == 1
    assert len(summary_reg["selected"]) == 1

    # Also test --sort both with one winning view and one regressing view
    view_dir2 = s3d_root / "scene_03250" / "2D_rendering" / "0" / "perspective" / "full" / "1"
    view_dir2.mkdir(parents=True)
    Image.new("RGB", (64, 64), (180, 180, 180)).save(view_dir2 / "rgb_rawlight.png")
    (view_dir2 / "depth.png").write_bytes(b"")
    (view_dir2 / "camera_pose.txt").write_text("0 0 1500 1 0 0 0 0 1 0.5 0.5\n")

    def _both_pose_errors(recon: Any, aln: Any, pp: Any, vd: str) -> tuple[float, float]:
        is_none = float(aln["M"][0, 2]) > 10.0
        if vd.endswith(os.sep + "0"):
            return (2.5, 45.0) if is_none else (0.15, 3.0)  # win
        return (0.2, 3.0) if is_none else (2.4, 45.0)  # regression

    monkeypatch.setattr(demo_comparison, "pose_errors", _both_pose_errors)
    out_dir_both = tmp_path / "demo_out_both"
    monkeypatch.setattr(
        "sys.argv",
        [
            "demo_comparison.py",
            "--s3d_root",
            str(s3d_root),
            "--photo_sem_source",
            "gt",
            "--scenes",
            "3250",
            "3251",
            "--sort",
            "both",
            "--top_k",
            "1",
            "--output",
            str(out_dir_both),
        ],
    )
    demo_comparison.main()
    summary_both = json.loads((out_dir_both / "summary.json").read_text(encoding="utf-8"))
    assert summary_both["sort"] == "both"
    assert len(summary_both["wins"]) == 1
    assert len(summary_both["regressions"]) == 1
    assert summary_both["selected"] == summary_both["wins"]
    assert Path(summary_both["wins"][0]["panel_2d"]).exists()
    assert Path(summary_both["regressions"][0]["panel_2d"]).exists()

    # Validate runners/colab_demo.ipynb contract
    nb_path = REPO_ROOT / "runners" / "colab_demo.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        lines = [ln for ln in "".join(cell["source"]).splitlines() if not ln.lstrip().startswith(("!", "%"))]
        ast.parse("\n".join(lines), filename=f"colab_demo.ipynb:{cell.get('id')}")
    clone_src = "".join(next(c["source"] for c in nb["cells"] if c.get("id") == "clone-install"))
    env_src = "".join(next(c["source"] for c in nb["cells"] if c.get("id") == "env-setup"))
    cell_ids = [c.get("id") for c in nb["cells"]]
    assert 'BRANCH = "final"' in clone_src
    assert 'SORT_MODE = "regressions"' in env_src
    assert "lambda-sweep" in cell_ids
