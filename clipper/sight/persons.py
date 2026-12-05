"""S2 Person Detection & Counting (PekingU/rtdetr_r18vd, Apache 2.0).

Counts distinct people visible per timestamp across the 2 fps timeline, running
batched on GPU and flushing VRAM cleanly afterwards (Rule R4).
"""
from __future__ import annotations

import gc
import logging
from typing import Any, Dict, List

import cv2
import torch

from .models import VisualFrame

logger = logging.getLogger("clipper.sight.persons")


def run_person_counting(
    frame_paths: List[str],
    visual_frames: List[VisualFrame],
    model_id: str = "PekingU/rtdetr_r18vd",
    batch_size: int = 32,
    score_threshold: float = 0.50,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict[str, Any]:
    """Run RT-DETR-R18 over 2 fps frames in batches and populate `people_count`."""
    if not frame_paths:
        return {"frames": 0, "mean_people": 0.0, "max_people": 0}

    from PIL import Image
    from transformers import RTDetrImageProcessor, RTDetrForObjectDetection

    logger.info(f"Loading RT-DETR ({model_id}) on {device}...")
    processor = RTDetrImageProcessor.from_pretrained(model_id)
    model = RTDetrForObjectDetection.from_pretrained(model_id).to(device)
    model.eval()

    inputs = outputs = probs = scores = labels = person_mask = None
    try:
        counts: List[int] = []
        for start_i in range(0, len(frame_paths), batch_size):
            batch_paths = frame_paths[start_i:start_i + batch_size]
            images = []
            valid_indices = []
            for offset, p in enumerate(batch_paths):
                fr = cv2.imread(p)
                if fr is None:
                    continue
                fr_small = cv2.resize(fr, (640, 360))
                images.append(Image.fromarray(cv2.cvtColor(fr_small, cv2.COLOR_BGR2RGB)))
                valid_indices.append(start_i + offset)
            if not images:
                continue

            inputs = processor(images=images, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)

            # RT-DETR logits shape: (B, Q, C), COCO class 0 == 'person'
            probs = outputs.logits.softmax(-1)[..., :-1]
            scores, labels = probs.max(-1)
            person_mask = (labels == 0) & (scores >= score_threshold)
            batch_counts = person_mask.sum(dim=-1).tolist()

            for frame_i, cnt in zip(valid_indices, batch_counts):
                c_int = int(cnt)
                if frame_i < len(visual_frames):
                    visual_frames[frame_i].people_count = c_int
                counts.append(c_int)

        mean_p = round(sum(counts) / max(len(counts), 1), 2)
        max_p = max(counts) if counts else 0
        logger.info(f"S2 RT-DETR: processed {len(counts)} frames, mean_people={mean_p}, max_people={max_p}")
        return {"frames": len(counts), "mean_people": mean_p, "max_people": max_p}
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
