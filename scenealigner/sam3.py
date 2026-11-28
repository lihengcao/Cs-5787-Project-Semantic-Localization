"""Open-vocabulary SAM 3 photo segmentation, confidence combination, and compact disk caching."""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

from .semantics import ClipTextEncoder, align_mask_to_grid, normalize_label

if TYPE_CHECKING:
    from .preprocess import ReconMode

DEFAULT_SAM3_MODEL = "facebook/sam3"
DEFAULT_SAM3_SCORE_THR = 0.3
DEFAULT_SAM3_MASK_THR = 0.5

S3D_INDOOR_CONCEPTS: tuple[str, ...] = (
    "wall",
    "door",
    "window",
    "cabinet",
    "bed",
    "sofa",
    "table",
    "chair",
    "curtain",
    "sink",
    "toilet",
    "bathtub",
)
S3D_STRUCTURAL_CONCEPTS: tuple[str, ...] = ("wall", "door", "window")


def resolve_sam3_concepts(
    *,
    structural_only: bool = False,
    concepts: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Resolve and normalize the concept prompt list for SAM 3."""
    if concepts is None:
        return S3D_STRUCTURAL_CONCEPTS if structural_only else S3D_INDOOR_CONCEPTS
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in concepts:
        norm = normalize_label(raw)
        if norm and norm not in seen:
            seen.add(norm)
            cleaned.append(norm)
    if not cleaned:
        raise ValueError("SAM 3 concept list must contain at least one non-empty label.")
    return tuple(cleaned)


def sam3_cache_preset_key(
    concepts: Sequence[str],
    *,
    model_name: str = DEFAULT_SAM3_MODEL,
    score_thr: float = DEFAULT_SAM3_SCORE_THR,
    mask_thr: float = DEFAULT_SAM3_MASK_THR,
) -> str:
    """Deterministic cache namespace key matching runners/pipeline.py."""
    norm = list(resolve_sam3_concepts(concepts=concepts))
    if tuple(norm) == S3D_STRUCTURAL_CONCEPTS:
        prefix = "struct3"
    elif tuple(norm) == S3D_INDOOR_CONCEPTS:
        prefix = "indoor12"
    else:
        prefix = f"custom{len(norm)}"
    payload = json.dumps(
        {
            "concepts": norm,
            "model": str(model_name),
            "score_thr": round(float(score_thr), 4),
            "mask_thr": round(float(mask_thr), 4),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{digest}"


def combine_recon_and_photo_conf(
    recon_conf: NDArray[np.floating[Any]],
    photo_conf: NDArray[np.floating[Any]] | None,
) -> NDArray[np.float32]:
    """Multiply Pi3 reconstruction confidence by optional 2D photo mask confidence."""
    r_conf = np.asarray(recon_conf, dtype=np.float32)
    r_conf = np.where(np.isfinite(r_conf) & (r_conf > 0.0), r_conf, np.float32(0.0))
    if photo_conf is None:
        return r_conf
    p_conf = np.asarray(photo_conf, dtype=np.float32)
    if p_conf.ndim == 2 and r_conf.ndim == 3:
        p_conf = p_conf[None, ...]
    if p_conf.shape != r_conf.shape:
        raise ValueError(f"photo_conf shape {p_conf.shape} must match recon conf shape {r_conf.shape}")
    p_conf = np.where(np.isfinite(p_conf) & (p_conf > 0.0), p_conf, np.float32(0.0))
    return (r_conf * p_conf).astype(np.float32, copy=False)


class Sam3Segmenter:
    """Lazy-loaded SAM 3 concept segmenter caching vision features across prompts per image."""

    def __init__(
        self,
        model_name: str = DEFAULT_SAM3_MODEL,
        *,
        device: str | None = None,
        score_thr: float = DEFAULT_SAM3_SCORE_THR,
        mask_thr: float = DEFAULT_SAM3_MASK_THR,
    ) -> None:
        if not (0.0 <= score_thr <= 1.0):
            raise ValueError(f"score_thr must lie in [0, 1], got {score_thr}")
        if not (0.0 <= mask_thr <= 1.0):
            raise ValueError(f"mask_thr must lie in [0, 1], got {mask_thr}")
        self.model_name = model_name
        self.device = device
        self.score_thr = float(score_thr)
        self.mask_thr = float(mask_thr)
        self._model: Any = None
        self._processor: Any = None
        self._dtype: Any = None

    def _load(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        import torch
        try:
            import transformers  # type: ignore[import-not-found]
        except ImportError as err:
            raise ImportError(
                "SAM 3 requires transformers>=5.0 with Sam3Model/Sam3Processor "
                "(e.g. `pip install -U 'transformers>=5.0,<6' accelerate`)."
            ) from err

        sam3_model_cls = getattr(transformers, "Sam3Model", None)
        sam3_proc_cls = getattr(transformers, "Sam3Processor", None)
        if sam3_model_cls is None or sam3_proc_cls is None:
            raise ImportError(
                "Installed transformers does not expose Sam3Model/Sam3Processor. "
                "Upgrade with `pip install -U 'transformers>=5.0,<6' accelerate`."
            )

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if str(self.device).startswith("cuda") and torch.cuda.is_available():
            self._dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self._dtype = torch.float32

        try:
            self._processor = sam3_proc_cls.from_pretrained(self.model_name)
            self._model = (
                sam3_model_cls.from_pretrained(self.model_name, dtype=self._dtype)
                .to(self.device)
                .eval()
            )
        except Exception as err:
            msg = str(err).lower()
            if any(tok in msg for tok in ("401", "403", "gated", "unauthorized", "access")):
                raise RuntimeError(
                    f"Access to {self.model_name} requires accepting the license on Hugging Face "
                    f"(https://huggingface.co/{self.model_name}) and configuring HF_TOKEN."
                ) from err
            raise

    def segment_image(
        self,
        image: str | os.PathLike[str] | Image.Image,
        concepts: Sequence[str],
        *,
        text_encoder: ClipTextEncoder | None = None,
        target_size: int | None = 518,
        mode: ReconMode = "pad",
    ) -> tuple[NDArray[np.uint8], NDArray[np.float16], NDArray[np.float32], list[str]]:
        """Run concept-prompted SAM 3 on one image and return aligned (sem_idx, palette, conf, labels)."""
        import torch

        clean_concepts = list(resolve_sam3_concepts(concepts=concepts))
        if len(clean_concepts) > 255:
            raise ValueError(f"At most 255 concepts are supported for uint8 semantic maps, got {len(clean_concepts)}")
        if isinstance(image, (str, os.PathLike)):
            with Image.open(image) as raw_img:
                pil_img = ImageOps.exif_transpose(raw_img).convert("RGB")
        else:
            pil_img = image.convert("RGB")
        width, height = pil_img.size

        self._load()
        assert self._model is not None and self._processor is not None

        img_inputs = self._processor(images=pil_img, return_tensors="pt")
        pixel_values = img_inputs["pixel_values"].to(device=self.device, dtype=self._dtype)
        with torch.no_grad():
            vision_embeds = self._model.get_vision_features(pixel_values=pixel_values)

        best_idx = np.zeros((height, width), dtype=np.uint8)
        best_conf = np.zeros((height, width), dtype=np.float32)

        for cid, concept in enumerate(clean_concepts, start=1):
            raw_text_inputs = self._processor(text=concept, return_tensors="pt")
            text_inputs = {
                k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in raw_text_inputs.items()
            }
            with torch.no_grad():
                outputs = self._model(vision_embeds=vision_embeds, **text_inputs)
            results = self._processor.post_process_instance_segmentation(
                outputs,
                threshold=self.score_thr,
                mask_threshold=self.mask_thr,
                target_sizes=[(height, width)],
            )[0]
            scores = results.get("scores", ())
            masks = results.get("masks", ())
            for score, mask in zip(scores, masks):
                s_val = float(score.item() if hasattr(score, "item") else score)
                if not np.isfinite(s_val) or s_val < self.score_thr:
                    continue
                if hasattr(mask, "detach"):
                    t_mask = mask.detach()
                    if t_mask.dtype == torch.bool:
                        mask_bool = t_mask.cpu().numpy()
                    else:
                        mask_bool = t_mask.to(dtype=torch.float32).cpu().numpy() > 0.5
                else:
                    mask_bool = np.asarray(mask, dtype=np.float32) > 0.5
                if mask_bool.shape != (height, width):
                    raise ValueError(
                        f"SAM 3 returned mask shape {mask_bool.shape}, expected {(height, width)}"
                    )
                take = mask_bool & (s_val > best_conf)
                best_idx[take] = np.uint8(cid)
                best_conf[take] = np.float32(min(max(s_val, 0.0), 1.0))

        if target_size is not None:
            best_idx, best_conf = align_mask_to_grid(
                best_idx, target_size=target_size, mode=mode, conf=best_conf
            )
            best_conf = np.where(best_idx > 0, best_conf, np.float32(0.0)).astype(np.float32, copy=False)

        used_cids = sorted(int(c) for c in np.unique(best_idx) if int(c) > 0)
        present_labels = [clean_concepts[c - 1] for c in used_cids]
        lut = np.zeros(len(clean_concepts) + 1, dtype=np.uint8)
        for new_cid, old_cid in enumerate(used_cids, start=1):
            lut[old_cid] = np.uint8(new_cid)
        compact_idx = lut[best_idx]

        encoder = text_encoder or ClipTextEncoder()
        palette = encoder.encode_palette(present_labels)
        return compact_idx.astype(np.uint8, copy=False), palette, best_conf.astype(np.float32, copy=False), present_labels


def view_sam3_cache_prefix(
    cache_dir: str,
    scene: int,
    scene_dir: str,
    view_dir: str,
    preset_key: str,
) -> str:
    """Build a safe per-view SAM 3 cache prefix under cache_dir/<preset_key>/scene_XXXXX/."""
    rel = os.path.normpath(os.path.relpath(view_dir, scene_dir))
    if rel == "." or rel.startswith("..") or os.path.isabs(rel):
        raise ValueError(f"view_dir {view_dir!r} must reside inside scene_dir {scene_dir!r}")
    safe_name = rel.replace(os.sep, "__")
    return os.path.join(cache_dir, preset_key, f"scene_{int(scene):05d}", safe_name)


def _atomic_write_image(path: str, img: Image.Image) -> None:
    tmp = f"{path}.tmp.{os.getpid()}.png"
    try:
        img.save(tmp)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def save_sam3_view_cache(
    prefix: str,
    sem_idx: NDArray[np.uint8],
    sem_conf: NDArray[np.float32],
    labels: Sequence[str],
) -> None:
    """Atomically persist 2D SAM 3 index map, quantized confidence map, and label list."""
    parent = os.path.dirname(prefix)
    if parent:
        os.makedirs(parent, exist_ok=True)
    idx_u8 = np.asarray(sem_idx, dtype=np.uint8)
    conf_u8 = np.clip(np.round(np.asarray(sem_conf, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
    _atomic_write_image(f"{prefix}_sem_idx.png", Image.fromarray(idx_u8))
    _atomic_write_image(f"{prefix}_sem_rel.png", Image.fromarray(conf_u8))
    lbl_path = f"{prefix}_labels.json"
    tmp_lbl = f"{lbl_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_lbl, "w", encoding="utf-8") as f:
            json.dump(list(labels), f)
        os.replace(tmp_lbl, lbl_path)
    except BaseException:
        if os.path.exists(tmp_lbl):
            os.remove(tmp_lbl)
        raise


def load_sam3_view_cache(
    prefix: str,
    text_encoder: ClipTextEncoder,
    *,
    expected_shape: tuple[int, int] | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.float16], NDArray[np.float32], list[str]] | None:
    """Load cached SAM 3 2D prediction and encode its CLIP palette, or cleanup & return None if invalid."""
    idx_path = f"{prefix}_sem_idx.png"
    rel_path = f"{prefix}_sem_rel.png"
    lbl_path = f"{prefix}_labels.json"
    if not (os.path.isfile(idx_path) and os.path.isfile(rel_path) and os.path.isfile(lbl_path)):
        return None
    try:
        with Image.open(idx_path) as im_idx:
            sem_idx = np.array(im_idx.convert("L"), dtype=np.uint8)
        with Image.open(rel_path) as im_rel:
            sem_conf = np.array(im_rel.convert("L"), dtype=np.float32) / 255.0
        with open(lbl_path, encoding="utf-8") as f:
            labels = json.load(f)
        if not isinstance(labels, list) or not all(isinstance(lbl, str) for lbl in labels):
            raise ValueError("Invalid labels JSON")
        if sem_idx.shape != sem_conf.shape:
            raise ValueError(f"Shape mismatch: {sem_idx.shape} vs {sem_conf.shape}")
        if expected_shape is not None and sem_idx.shape != expected_shape:
            raise ValueError(f"Expected shape {expected_shape}, got {sem_idx.shape}")
        if sem_idx.size > 0 and int(sem_idx.max()) > len(labels):
            raise ValueError(f"sem_idx max {int(sem_idx.max())} exceeds labels count {len(labels)}")
        palette = text_encoder.encode_palette(labels)
        return sem_idx, palette, sem_conf, labels
    except (OSError, ValueError, json.JSONDecodeError):
        for p in (idx_path, rel_path, lbl_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        return None


def load_view_sam3_semantics(
    view_dir: str,
    segmenter: Sam3Segmenter | None,
    text_encoder: ClipTextEncoder,
    *,
    concepts: Sequence[str],
    target_size: int | None = 518,
    mode: ReconMode = "pad",
    cache_prefix: str | None = None,
    segmenter_factory: Callable[[], Sam3Segmenter] | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.float16], NDArray[np.float32], list[str]]:
    """Load SAM 3 semantics for a Structured3D view from cache or run segmenter on rgb_rawlight.png."""
    expected_shape = (target_size, target_size) if target_size is not None else None
    if cache_prefix is not None:
        cached = load_sam3_view_cache(cache_prefix, text_encoder, expected_shape=expected_shape)
        if cached is not None:
            return cached

    active_segmenter = segmenter if segmenter is not None else (segmenter_factory() if segmenter_factory else None)
    if active_segmenter is None:
        raise ValueError("segmenter or segmenter_factory is required on SAM 3 cache miss")

    rgb_path = os.path.join(view_dir, "rgb_rawlight.png")
    sem_idx, palette, sem_conf, labels = active_segmenter.segment_image(
        rgb_path,
        concepts,
        text_encoder=text_encoder,
        target_size=target_size,
        mode=mode,
    )
    if cache_prefix is not None:
        save_sam3_view_cache(cache_prefix, sem_idx, sem_conf, labels)
    return sem_idx, palette, sem_conf, labels
