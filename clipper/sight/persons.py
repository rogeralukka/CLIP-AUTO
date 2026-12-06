"""S2 Person Detection & Counting (PekingU/rtdetr_r18vd, Apache 2.0).

Counts distinct people visible per timestamp across the 2 fps timeline, running
batched in FP16 on GPU within a <=2.5 GB VRAM budget and flushing cleanly (Rule R4).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import logging
from typing import Any, Dict, List, Tuple

import cv2
import torch

from .models import VisualFrame

logger = logging.getLogger("clipper.sight.persons")


def _load_rgb_batch(paths_and_indices: List[Tuple[int, str]], size: Tuple[int, int]):
    from PIL import Image
    images = []
    valid_indices = []
    for idx, p in paths_and_indices:
        fr = cv2.imread(p)
        if fr is None:
            continue
        fr_small = cv2.resize(fr, size)
        images.append(Image.fromarray(cv2.cvtColor(fr_small, cv2.COLOR_BGR2RGB)))
        valid_indices.append(idx)
    return valid_indices, images


def run_person_counting(
    frame_paths: List[str],
    visual_frames: List[VisualFrame],
    model_id: str = "PekingU/rtdetr_r18vd",
    batch_size: int = 8,
    input_size: Tuple[int, int] = (640, 360),
    sample_stride: int = 2,
    use_fp16: bool = True,
    score_threshold: float = 0.50,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict[str, Any]:
    """Run RT-DETR-R18 over sampled frames in FP16 micro-batches (<= 2.5 GB VRAM)."""
    if not frame_paths:
        return {"frames": 0, "mean_people": 0.0, "max_people": 0}

    from transformers import RTDetrImageProcessor, RTDetrForObjectDetection

    stride = max(1, int(sample_stride))
    sampled_indices = list(range(0, len(frame_paths), stride))

    fp16 = bool(use_fp16 and str(device).startswith("cuda"))
    logger.info(
        f"Loading RT-DETR ({model_id}) on {device} "
        f"(fp16={fp16}, batch={batch_size}, stride={stride}, size={input_size})..."
    )
    processor = RTDetrImageProcessor.from_pretrained(model_id)
    model = RTDetrForObjectDetection.from_pretrained(model_id)
    if fp16:
        model = model.half()
    model = model.to(device).eval()

    inputs = outputs = probs = scores = labels = person_mask = None
    try:
        counts: List[int] = []
        batches = [
            [(fi, frame_paths[fi]) for fi in sampled_indices[start_i:start_i + batch_size]]
            for start_i in range(0, len(sampled_indices), batch_size)
        ]

        with ThreadPoolExecutor(max_workers=2) as loader_pool, torch.inference_mode():
            next_fut = loader_pool.submit(_load_rgb_batch, batches[0], input_size) if batches else None
            for bi in range(len(batches)):
                valid_indices, images = next_fut.result()
                if bi + 1 < len(batches):
                    next_fut = loader_pool.submit(_load_rgb_batch, batches[bi + 1], input_size)
                if not images:
                    continue

                raw_inp = processor(images=images, return_tensors="pt")
                if fp16:
                    inputs = {
                        k: (v.half().to(device, non_blocking=True) if v.is_floating_point() else v.to(device, non_blocking=True))
                        for k, v in raw_inp.items()
                    }
                else:
                    inputs = {k: v.to(device, non_blocking=True) for k, v in raw_inp.items()}
                outputs = model(**inputs)

                # RT-DETR logits shape: (B, Q, C), COCO class 0 == 'person'
                probs = outputs.logits.softmax(-1)[..., :-1]
                scores, labels = probs.max(-1)
                person_mask = (labels == 0) & (scores >= score_threshold)
                batch_counts = person_mask.sum(dim=-1).tolist()

                for frame_i, cnt in zip(valid_indices, batch_counts):
                    c_int = int(cnt)
                    for off in range(stride):
                        fi = frame_i + off
                        if fi < len(visual_frames):
                            visual_frames[fi].people_count = c_int
                            counts.append(c_int)

        mean_p = round(sum(counts) / max(len(counts), 1), 2)
        max_p = max(counts) if counts else 0
        logger.info(
            f"S2 RT-DETR: evaluated {len(sampled_indices)}/{len(frame_paths)} frames, "
            f"mean_people={mean_p}, max_people={max_p}"
        )
        return {"frames": len(counts), "sampled_frames": len(sampled_indices), "mean_people": mean_p, "max_people": max_p}
    finally:
        del inputs, outputs, probs, scores, labels, person_mask
        try:
            model.cpu()
        except Exception:
            pass
        del model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
