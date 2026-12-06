"""S3 Cutscene, Letterbox, HUD Persistence & Shot Boundary Detection (TransNetV2).

Combines TransNetV2 shot transitions with deterministic visual checks:
- Letterbox bars (cinematic black bars top & bottom)
- Stream HUD persistence (detects HUD hidden during cutscenes / overlays)
- Scene mode per timestamp: "gameplay" | "cutscene" | "irl"
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .models import VisualFrame

logger = logging.getLogger("clipper.sight.cutscene")

DEFAULT_TRANSNET_PATH = "models/transnetv2.onnx"


def _corner_hud_edge_energy(
    gray: np.ndarray,
    facecam_box: Optional[Tuple[int, int, int, int]] = None,
) -> float:
    """Compute Sobel edge density in typical gameplay HUD corners (excluding facecam)."""
    h, w = gray.shape[:2]
    edges = cv2.Canny(gray, 60, 150) > 0
    if facecam_box is not None:
        fx, fy, fw, fh = facecam_box
        x0, y0 = max(0, fx - 6), max(0, fy - 6)
        x1, y1 = min(w, fx + fw + 6), min(h, fy + fh + 6)
        edges[y0:y1, x0:x1] = False

    corners = [
        edges[:int(0.22 * h), :int(0.26 * w)],              # top-left (minimap/alerts)
        edges[:int(0.22 * h), int(0.74 * w):],              # top-right (wanted/money/HUD)
        edges[int(0.78 * h):int(0.94 * h), :int(0.25 * w)], # bottom-left (minimap)
    ]
    vals = [float(np.mean(c)) for c in corners if c.size > 0]
    return float(np.mean(vals)) if vals else 0.0


def _is_letterboxed(gray: np.ndarray) -> bool:
    """True if top 10% and bottom 10% are solid dark cinema bars while center has picture."""
    h, _ = gray.shape[:2]
    bar = max(4, int(0.09 * h))
    top = gray[:bar, :]
    bot = gray[h - bar:, :]
    mid = gray[int(0.25 * h):int(0.75 * h), :]
    top_dark = float(np.mean(top)) < 18.0 and float(np.std(top)) < 10.0
    bot_dark = float(np.mean(bot)) < 18.0 and float(np.std(bot)) < 10.0
    mid_bright = float(np.mean(mid)) > 24.0
    return top_dark and bot_dark and mid_bright


def run_cutscene_and_shots(
    frame_paths: List[str],
    visual_frames: List[VisualFrame],
    transnet_path: str = DEFAULT_TRANSNET_PATH,
    cut_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Run TransNetV2 + letterbox + HUD-hidden + IRL/gameplay classification."""
    if not frame_paths:
        return {"frames": 0, "shot_cuts": 0, "cutscene_frames": 0, "irl_frames": 0, "gameplay_frames": 0}

    def _prep_one(item: Tuple[int, str]) -> Tuple[np.ndarray, bool, float]:
        idx, p = item
        fr = cv2.imread(p)
        if fr is None:
            return np.zeros((27, 48, 3), dtype=np.float32), False, 0.0
        th = cv2.resize(fr, (48, 27)).astype(np.float32)
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        lb = _is_letterboxed(gray)
        fc_box = visual_frames[idx].facecam_box if idx < len(visual_frames) else None
        return th, lb, _corner_hud_edge_energy(gray, facecam_box=fc_box)

    items = list(enumerate(frame_paths))
    if len(items) > 16:
        with ThreadPoolExecutor(max_workers=6) as pool:
            prepped = list(pool.map(_prep_one, items))
    else:
        prepped = [_prep_one(it) for it in items]

    thumbs = [p[0] for p in prepped]
    letterbox_flags = [p[1] for p in prepped]
    hud_energies = [p[2] for p in prepped]

    # 1. TransNetV2 shot transitions over 100-frame windows (parallel CPU ONNX sessions)
    shot_cuts: List[bool] = [False] * len(frame_paths)
    if os.path.isfile(transnet_path):
        import onnxruntime as ort
        arr = np.asarray(thumbs, dtype=np.float32)
        orig_n = len(arr)
        rem = orig_n % 100
        if rem:
            pad = np.zeros((100 - rem, 27, 48, 3), dtype=np.float32)
            arr = np.concatenate([arr, pad], axis=0)
        n_chunks = len(arr) // 100
        n_sess = min(2, max(1, n_chunks // 6))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4 if n_sess == 2 else 8
        sessions = [ort.InferenceSession(transnet_path, sess_options=opts) for _ in range(n_sess)]
        inp_name = sessions[0].get_inputs()[0].name
        try:
            def _run_chunk(b: int):
                chunk = arr[b * 100:(b + 1) * 100][None, ...]
                out = sessions[b % n_sess].run(None, {inp_name: chunk})
                return b, np.asarray(out[0]).reshape(-1)

            if n_sess > 1:
                with ThreadPoolExecutor(max_workers=n_sess) as pool:
                    chunk_outs = list(pool.map(_run_chunk, range(n_chunks)))
            else:
                chunk_outs = [_run_chunk(b) for b in range(n_chunks)]

            for b, preds in chunk_outs:
                for local_i, prob in enumerate(preds):
                    g_i = b * 100 + local_i
                    if g_i < orig_n and float(prob) >= cut_threshold:
                        shot_cuts[g_i] = True
        finally:
            for s in sessions:
                del s
            sessions.clear()
            gc.collect()

    # 2. HUD visibility baseline: median corner edge density across non-letterboxed frames
    non_lb = [e for e, lb in zip(hud_energies, letterbox_flags) if not lb and e > 0.005]
    hud_median = float(np.median(non_lb)) if non_lb else 0.0

    sample_h = 480
    first_fr = cv2.imread(frame_paths[0])
    if first_fr is not None:
        sample_h = first_fr.shape[0]

    cut_cnt = 0
    cutscene_cnt = 0
    irl_cnt = 0
    gameplay_cnt = 0

    for i, vf in enumerate(visual_frames):
        if i >= len(frame_paths):
            break
        lb = letterbox_flags[i]
        he = hud_energies[i]
        # Fullscreen IRL cam detection: large face height (>= 18% of frame)
        fc_box = vf.facecam_box
        large_face = fc_box is not None and (fc_box[3] / max(sample_h, 1)) >= 0.18
        hud_hidden = bool(hud_median > 0.02 and he < (0.35 * hud_median))

        vf.is_shot_cut = shot_cuts[i]
        vf.is_letterbox = lb
        vf.hud_hidden = hud_hidden
        vf.is_cutscene = bool(lb or (hud_hidden and not large_face and not vf.mouth_moving))

        if large_face or (hud_hidden and not vf.is_cutscene and vf.num_faces >= 1):
            vf.scene_type = "irl"
            irl_cnt += 1
        elif vf.is_cutscene:
            vf.scene_type = "cutscene"
            cutscene_cnt += 1
        else:
            vf.scene_type = "gameplay"
            gameplay_cnt += 1

        if vf.is_shot_cut:
            cut_cnt += 1

    logger.info(
        f"S3 Cutscene/Shots: shots={cut_cnt}, cutscene={cutscene_cnt}, "
        f"gameplay={gameplay_cnt}, irl={irl_cnt}"
    )
    return {
        "frames": len(frame_paths),
        "shot_cuts": cut_cnt,
        "cutscene_frames": cutscene_cnt,
        "gameplay_frames": gameplay_cnt,
        "irl_frames": irl_cnt,
    }
