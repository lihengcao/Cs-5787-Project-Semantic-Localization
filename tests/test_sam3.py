"""Tests for Workstream 2b: SAM 3 open-vocabulary segmentation, caching, and CLI integration."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

import evaluate_s3d
import prepare_s3d
from scenealigner import structured3d as s3d
from scenealigner.sam3 import (
    S3D_INDOOR_CONCEPTS,
    S3D_STRUCTURAL_CONCEPTS,
    Sam3Segmenter,
    load_sam3_view_cache,
    load_view_sam3_semantics,
    resolve_sam3_concepts,
    sam3_cache_preset_key,
    save_sam3_view_cache,
    view_sam3_cache_prefix,
)
from scenealigner.semantics import load_semantic_map


class _OrthoTextEncoder:
    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def encode_palette(self, labels: list[str] | tuple[str, ...]) -> np.ndarray:
        palette = np.zeros((len(labels) + 1, self.dim), dtype=np.float32)
        for idx, _ in enumerate(labels, start=1):
            palette[idx, (idx - 1) % self.dim] = 1.0
        return palette.astype(np.float16)


def test_resolve_concepts_and_preset_key() -> None:
    assert resolve_sam3_concepts() == S3D_INDOOR_CONCEPTS
    assert len(S3D_INDOOR_CONCEPTS) == 12
    assert resolve_sam3_concepts(structural_only=True) == S3D_STRUCTURAL_CONCEPTS
    assert resolve_sam3_concepts(concepts=["Wall", "outwall", "sofa", "wall", ""]) == ("wall", "sofa")
    with pytest.raises(ValueError):
        resolve_sam3_concepts(concepts=["", "unknown"])
    with pytest.raises(ValueError):
        Sam3Segmenter(device="cpu").segment_image(
            Image.new("RGB", (8, 8)), [f"cls_{i}" for i in range(256)], text_encoder=_OrthoTextEncoder()  # type: ignore[arg-type]
        )

    k_in = sam3_cache_preset_key(S3D_INDOOR_CONCEPTS)
    k_st = sam3_cache_preset_key(S3D_STRUCTURAL_CONCEPTS)
    assert k_in.startswith("indoor12_")
    assert k_st.startswith("struct3_")
    assert k_in != k_st
    assert k_in != sam3_cache_preset_key(S3D_INDOOR_CONCEPTS, score_thr=0.4)
    assert k_in != sam3_cache_preset_key(S3D_INDOOR_CONCEPTS, model_name="other/sam3")


def test_sam3_segmenter_single_vision_pass_and_arbitration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vision_calls = 0
    seen_prompts: list[str] = []

    class _FakeModel:
        def to(self, device: str) -> "_FakeModel":
            return self

        def eval(self) -> "_FakeModel":
            return self

        def get_vision_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
            nonlocal vision_calls
            vision_calls += 1
            return torch.ones((1, 4, 8), dtype=torch.float32)

        def __call__(self, vision_embeds: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
            return {"prompt": kwargs["prompt"]}

    class _FakeProcessor:
        def __call__(
            self,
            *,
            images: Any = None,
            text: str | None = None,
            return_tensors: str = "pt",
        ) -> dict[str, Any]:
            if images is not None:
                return {"pixel_values": torch.zeros((1, 3, 16, 16), dtype=torch.float32)}
            assert text is not None
            seen_prompts.append(text)
            return {"prompt": text, "input_ids": torch.tensor([[1]])}

        def post_process_instance_segmentation(
            self,
            outputs: dict[str, Any],
            *,
            threshold: float,
            mask_threshold: float,
            target_sizes: list[tuple[int, int]],
        ) -> list[dict[str, Any]]:
            h, w = target_sizes[0]
            prompt = outputs["prompt"]
            if prompt == "wall":
                m = torch.zeros((1, h, w), dtype=torch.bfloat16)
                m[0, :, :] = 1.0
                return [{"scores": torch.tensor([0.60]), "masks": m}]
            if prompt == "door":
                m = torch.zeros((1, h, w), dtype=torch.bfloat16)
                m[0, 10:30, 10:30] = 1.0  # overlaps wall with higher score -> door wins
                return [{"scores": torch.tensor([0.90]), "masks": m}]
            if prompt == "chair":
                m = torch.ones((1, h, w), dtype=torch.float32)  # below score_thr=0.3 -> ignored
                return [{"scores": torch.tensor([0.20]), "masks": m}]
            return [{"scores": torch.empty(0), "masks": torch.empty((0, h, w))}]

    fake_tf = types.ModuleType("transformers")
    fake_tf.Sam3Model = types.SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeModel())  # type: ignore[attr-defined]
    fake_tf.Sam3Processor = types.SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeProcessor())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    img_path = tmp_path / "photo.png"
    Image.new("RGB", (80, 40), (128, 128, 128)).save(img_path)

    seg = Sam3Segmenter(device="cpu", score_thr=0.3)
    enc = _OrthoTextEncoder()
    sem_idx, pal, conf, labels = seg.segment_image(
        img_path, S3D_INDOOR_CONCEPTS, text_encoder=enc, target_size=518, mode="pad"  # type: ignore[arg-type]
    )

    assert vision_calls == 1
    assert seen_prompts == list(S3D_INDOOR_CONCEPTS)
    assert labels == ["wall", "door"]
    assert sem_idx.shape == (518, 518) and sem_idx.dtype == np.uint8
    assert conf.shape == (518, 518) and conf.dtype == np.float32
    assert pal.shape == (3, 16)
    # Padded top/bottom bands (landscape 80x40 -> 518x266 centered vertically, pad=126) have 0 index and 0 conf
    assert np.all(sem_idx[:100, :] == 0)
    assert np.all(conf[:100, :] == 0.0)
    assert int((sem_idx == 1).sum()) > 0
    assert int((sem_idx == 2).sum()) > 0
    assert float(conf[sem_idx == 2].max()) == pytest.approx(0.9, abs=1e-4)
    assert float(conf[sem_idx == 2].mean()) > float(conf[sem_idx == 1].mean())


def test_sam3_disk_cache_roundtrip_and_corruption(tmp_path: Path) -> None:
    enc = _OrthoTextEncoder()
    prefix = str(tmp_path / "cache" / "scene_03250" / "view0")
    idx = np.zeros((518, 518), dtype=np.uint8)
    idx[20:40, 20:40] = 1
    conf = np.zeros((518, 518), dtype=np.float32)
    conf[20:40, 20:40] = 0.8
    save_sam3_view_cache(prefix, idx, conf, ["wall"])

    loaded = load_sam3_view_cache(prefix, enc, expected_shape=(518, 518))  # type: ignore[arg-type]
    assert loaded is not None
    l_idx, l_pal, l_conf, l_lbls = loaded
    assert np.array_equal(l_idx, idx)
    assert l_lbls == ["wall"] and l_pal.shape == (2, 16)
    assert l_conf[25, 25] == pytest.approx(0.8, abs=1.0 / 255.0)

    # Factory must NOT be invoked on cache hit
    called = False

    def _boom() -> Sam3Segmenter:
        nonlocal called
        called = True
        raise AssertionError("segmenter_factory should not run on cache hit")

    hit = load_view_sam3_semantics(
        str(tmp_path),
        None,
        enc,  # type: ignore[arg-type]
        concepts=S3D_STRUCTURAL_CONCEPTS,
        cache_prefix=prefix,
        segmenter_factory=_boom,
    )
    assert not called and hit[3] == ["wall"]

    # Corrupt labels JSON triggers cleanup and None return
    Path(f"{prefix}_labels.json").write_text("{corrupt")
    assert load_sam3_view_cache(prefix, enc, expected_shape=(518, 518)) is None  # type: ignore[arg-type]
    assert not Path(f"{prefix}_sem_idx.png").exists()


def test_prepare_and_evaluate_s3d_sam3_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enc = _OrthoTextEncoder()
    s3d_root = tmp_path / "s3d"
    view_dir = s3d_root / "scene_03250" / "2D_rendering" / "0" / "perspective" / "full" / "0"
    view_dir.mkdir(parents=True)
    Image.new("RGB", (64, 64), (200, 200, 200)).save(view_dir / "rgb_rawlight.png")
    (view_dir / "depth.png").write_bytes(b"")
    (view_dir / "camera_pose.txt").write_bytes(b"")

    h, w = 8, 8
    xx, yy = np.meshgrid(np.linspace(-2.0, 2.0, w), np.linspace(-2.0, 2.0, h))
    zz = np.linspace(0.5, 2.5, h * w).reshape(h, w)
    world_points = np.stack([xx, yy, zz], axis=-1).astype(np.float64)
    pi3_recon: dict[str, Any] = {
        "points_cam0": np.stack([xx, zz, yy], axis=-1).astype(np.float32)[None, ...],
        "conf": np.linspace(1.0, 3.0, h * w, dtype=np.float32).reshape(1, h, w),
        "extrinsics": np.eye(4, dtype=np.float32)[None, ...],
        "est_gravity_cam": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "preprocessed_images": np.zeros((1, h, w, 3), dtype=np.uint8),
        "image_sizes": np.array([[h, w]], dtype=np.int64),
    }

    plan_img = Image.new("L", (512, 512), 255)
    plan_img.putpixel((100, 100), 0)
    plan_params = ((0.0, 0.0), 1.0, (0, 0))

    monkeypatch.setattr(s3d, "TRAIN_SCENES", range(3250, 3251))
    monkeypatch.setattr(s3d, "TEST_SCENES", range(3250, 3251))
    monkeypatch.setattr(s3d, "load_floorplan", lambda d: (plan_img, plan_params))
    monkeypatch.setattr(
        s3d,
        "load_semantic_floorplan",
        lambda d, text_encoder=None, include_rooms=False, plan_params=None: (
            np.ones((512, 512), dtype=np.uint8),
            (text_encoder or enc).encode_palette(["wall"]),
            ["wall"],
        ),
    )
    monkeypatch.setattr(s3d, "load_world_points", lambda vd: world_points)
    monkeypatch.setattr(
        s3d, "world_to_plan", lambda wp, pp: np.full(wp.shape[:2] + (2,), 100.0, dtype=np.float64)
    )
    monkeypatch.setattr(prepare_s3d, "load_models", lambda recon_model="pi3-original": (object(), object()))
    monkeypatch.setattr(prepare_s3d, "reconstruct", lambda imgs, m, g: pi3_recon)
    monkeypatch.setattr(prepare_s3d, "ClipTextEncoder", lambda *a, **kw: enc)

    seg_calls = 0

    class _StubSam3Segmenter:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pass

        def segment_image(
            self,
            image: Any,
            concepts: Any,
            *,
            text_encoder: Any = None,
            target_size: int | None = 518,
            mode: str = "pad",
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
            nonlocal seg_calls
            seg_calls += 1
            idx = np.ones((h, w), dtype=np.uint8)
            conf = np.full((h, w), 0.75, dtype=np.float32)
            pal = (text_encoder or enc).encode_palette(["wall"])
            return idx, pal, conf, ["wall"]

    monkeypatch.setattr(prepare_s3d, "Sam3Segmenter", _StubSam3Segmenter)
    monkeypatch.setattr(evaluate_s3d, "Sam3Segmenter", _StubSam3Segmenter)

    sam3_cache = tmp_path / "sam3_cache"
    prep_out = tmp_path / "prep_sam3"
    monkeypatch.setattr(
        "sys.argv",
        [
            "prepare_s3d.py",
            "--s3d_root",
            str(s3d_root),
            "--output",
            str(prep_out),
            "--scenes",
            "3250",
            "3251",
            "--photo_sem_source",
            "sam3",
            "--sam3_cache",
            str(sam3_cache),
        ],
    )
    prepare_s3d.main()
    assert seg_calls == 1
    df = pd.read_csv(prep_out / "scenes_3250_3251.csv")
    assert len(df) == 2
    sem_idx, pal, _ = load_semantic_map(str(prep_out / str(df["density_sem"].iloc[0])))
    assert sem_idx.shape == (512, 512) and pal.shape[1] == 16

    # Verify cache was populated and evaluate_s3d hits it with 0 extra Sam3Segmenter calls
    preset = sam3_cache_preset_key(S3D_INDOOR_CONCEPTS)
    prefix = view_sam3_cache_prefix(str(sam3_cache), 3250, str(s3d_root / "scene_03250"), str(view_dir), preset)
    assert Path(f"{prefix}_sem_idx.png").exists()

    # Re-write cached mask at 518x518 to match evaluate_s3d's expected_shape=(518, 518)
    save_sam3_view_cache(
        prefix,
        np.ones((518, 518), dtype=np.uint8),
        np.full((518, 518), 0.8, dtype=np.float32),
        ["wall"],
    )
    monkeypatch.setattr(evaluate_s3d, "load_models", lambda recon_model="pi3-original": (object(), object()))
    monkeypatch.setattr(evaluate_s3d, "load_model", lambda ckpt, dino=None: object())
    monkeypatch.setattr(
        evaluate_s3d, "load_semantic_adapter", lambda src, device=None: (evaluate_s3d.SemanticAdapter(), 0.5)
    )
    monkeypatch.setattr(evaluate_s3d, "ClipTextEncoder", lambda *a, **kw: enc)
    monkeypatch.setattr(
        evaluate_s3d,
        "reconstruct",
        lambda imgs, m, g: {
            "points_cam0": np.zeros((1, 518, 518, 3), dtype=np.float32),
            "conf": np.ones((1, 518, 518), dtype=np.float32),
            "extrinsics": np.eye(4, dtype=np.float32)[None, ...],
            "est_gravity_cam": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        },
    )
    seen_photo_sem: list[Any] = []

    def _fake_align(recon: Any, p_img: Any, model: Any, **kwargs: Any) -> dict[str, Any]:
        seen_photo_sem.append(kwargs.get("photo_sem"))
        return {"proj_params": {}, "M": np.eye(2, 3)}

    monkeypatch.setattr(evaluate_s3d, "align_to_floorplan", _fake_align)
    monkeypatch.setattr(evaluate_s3d, "pose_errors", lambda *a, **kw: (0.2, 5.0))

    eval_out = tmp_path / "eval_sam3"
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate_s3d.py",
            "--s3d_root",
            str(s3d_root),
            "--sem_modes",
            "consensus",
            "--photo_sem_source",
            "sam3",
            "--sam3_cache",
            str(sam3_cache),
            "--output_dir",
            str(eval_out),
        ],
    )
    evaluate_s3d.main()
    assert seg_calls == 1  # zero Sam3Segmenter invocations during eval due to cache hit
    assert len(seen_photo_sem) == 1
    p_idx, p_pal, p_conf = seen_photo_sem[0]
    assert p_idx.shape == (1, 518, 518) and p_pal.shape == (2, 16)
    assert p_conf.mean() == pytest.approx(0.8, abs=1.0 / 255.0)
    metrics = json.loads((eval_out / "eval_s3d_consensus.json").read_text())
    assert metrics["Pos@0.5m"] == 100.0
