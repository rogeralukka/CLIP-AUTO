"""S1 Facecam, Face Identity & Mouth Movement Analysis (YuNet + SFace).

Identifies the persistent streamer facecam region across the timeline (reusing
clipper.facecam clustering), verifies identity consistency with OpenCV SFace,
and measures aligned lower-face (mouth) movement per timestamp relative to the
stream's quiet facecam baseline.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from clipper.facecam import cluster_face_boxes
from .models import VisualFrame

logger = logging.getLogger("clipper.sight.faces")

DEFAULT_YUNET_PATH = "models/face_detection_yunet_2023mar.onnx"
DEFAULT_SFACE_PATH = "models/face_recognition_sface_2021dec.onnx"


def _aligned_lower_face_crop(frame_bgr: np.ndarray, box: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    """Extract normalized 20x24 lower-face (mouth/jaw) patch inside a face bbox."""
    h, w = frame_bgr.shape[:2]
    fx, fy, fw, fh = box
    x0, y0 = max(0, int(fx)), max(0, int(fy))
    x1, y1 = min(w, int(fx + fw)), min(h, int(fy + fh))
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return None
    face_g = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    face_r = cv2.resize(face_g, (48, 64)).astype(np.float32)
    face_r = (face_r - face_r.mean()) / (face_r.std() + 1.0)
    return face_r[40:60, 12:36]


def _pick_streamer_cluster(
    all_dets: List[Tuple[int, Tuple[int, int, int, int], float]],
    frame_w: int,
    frame_h: int,
    total_frames: int,
) -> Optional[Tuple[int, int, int, int]]:
    """Find the most consistent facecam box across the stream using clipper.facecam."""
    if not all_dets:
        return None
    det_pairs = [(float(idx), box) for idx, box, _ in all_dets]
    best = cluster_face_boxes(det_pairs, frame_w, frame_h)
    if not best:
        return None
    min_cnt = 1 if total_frames < 20 else max(5, int(total_frames * 0.05))
    if best.get("count", 0) < min_cnt:
        return None
    bx, by, bw, bh = best["median_box"]
    return int(bx), int(by), int(bw), int(bh)


def _active_speech_frame_indices(
    n_frames: int,
    fps: float,
    speech_spans: Optional[List[Tuple[float, float]]],
    pad_s: float = 0.5,
) -> List[int]:
    """Return sorted frame indices falling inside any [start - pad_s, end + pad_s] speech span."""
    if not speech_spans:
        return list(range(n_frames))
    seen = set()
    for s_t, e_t in speech_spans:
        i0 = max(0, int(np.floor((float(s_t) - pad_s) * fps)))
        i1 = min(n_frames - 1, int(np.ceil((float(e_t) + pad_s) * fps)))
        for fi in range(i0, i1 + 1):
            seen.add(fi)
    return sorted(seen)


def run_face_analysis(
    frame_paths: List[str],
    visual_frames: List[VisualFrame],
    yunet_path: str = DEFAULT_YUNET_PATH,
    sface_path: str = DEFAULT_SFACE_PATH,
    speech_spans: Optional[List[Tuple[float, float]]] = None,
    fps: float = 2.0,
) -> Dict[str, Any]:
    """Run YuNet face detection + SFace verification + mouth motion during speech frames."""
    if not frame_paths or not os.path.isfile(yunet_path):
        logger.warning(f"YuNet model missing or no frames ({yunet_path}); skipping S1 face analysis.")
        return {"facecam_box": None, "frames_with_facecam": 0, "mouth_moving_frames": 0}

    sample0 = cv2.imread(frame_paths[0])
    if sample0 is None:
        return {"facecam_box": None, "frames_with_facecam": 0, "mouth_moving_frames": 0}
    h, w = sample0.shape[:2]

    active_indices = _active_speech_frame_indices(len(frame_paths), fps, speech_spans, pad_s=0.5)
    if not active_indices:
        active_indices = list(range(len(frame_paths)))

    detector = cv2.FaceDetectorYN.create(yunet_path, "", (w, h), 0.55, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(sface_path, "") if os.path.isfile(sface_path) else None

    try:
        # Phase 1: Locate persistent facecam region & identity from evenly sampled active frames
        anchor_step = 1 if len(active_indices) <= 220 else max(1, len(active_indices) // 200)
        anchor_indices = active_indices[::anchor_step]
        anchor_dets: Dict[int, List[Tuple[Tuple[int, int, int, int], np.ndarray]]] = {}
        flat_dets: List[Tuple[int, Tuple[int, int, int, int], float]] = []

        for i in anchor_indices:
            fr = cv2.imread(frame_paths[i])
            if fr is None:
                continue
            fh, fw = fr.shape[:2]
            if (fw, fh) != (w, h):
                w, h = fw, fh
                detector.setInputSize((w, h))
            _, faces = detector.detect(fr)
            cur_list = []
            if faces is not None:
                for fc in faces:
                    bx, by, bw, bh = int(fc[0]), int(fc[1]), int(fc[2]), int(fc[3])
                    conf = float(fc[14])
                    if bw > 8 and bh > 8:
                        box = (bx, by, bw, bh)
                        cur_list.append((box, fc))
                        flat_dets.append((i, box, conf))
            anchor_dets[i] = cur_list
            if i < len(visual_frames):
                visual_frames[i].num_faces = len(cur_list)

        cam_box = _pick_streamer_cluster(flat_dets, w, h, len(anchor_indices))
        if cam_box is None:
            return {"facecam_box": None, "frames_with_facecam": 0, "mouth_moving_frames": 0}

        cx, cy, cw, ch = cam_box
        cam_cx, cam_cy = cx + cw * 0.5, cy + ch * 0.5
        max_dist = max(cw, ch, 40) * 1.8

        # Build canonical SFace identity vector for streamer facecam from up to 25 anchor samples
        streamer_emb: Optional[np.ndarray] = None
        if recognizer is not None:
            embs = []
            emb_step = max(1, len(anchor_indices) // 30)
            for i in anchor_indices[::emb_step]:
                if len(embs) >= 25:
                    break
                best_fc = None
                best_d = 1e9
                for box, fc in anchor_dets.get(i, []):
                    bx, by, bw, bh = box
                    d = abs((bx + bw * 0.5) - cam_cx) + abs((by + bh * 0.5) - cam_cy)
                    if d < best_d and d <= max_dist:
                        best_d = d
                        best_fc = fc
                if best_fc is not None:
                    fr = cv2.imread(frame_paths[i])
                    if fr is not None:
                        aligned = recognizer.alignCrop(fr, best_fc)
                        feat = recognizer.feature(aligned)
                        if feat is not None:
                            embs.append(feat.flatten())
            if len(embs) >= 3:
                mean_e = np.mean(embs, axis=0)
                nrm = float(np.linalg.norm(mean_e))
                if nrm > 1e-6:
                    streamer_emb = mean_e / nrm

        # Phase 2: Sequential YuNet (OpenCV 5 dnn5 is not safe across concurrent threads) + prefetched imread
        use_crop = (cw < 0.16 * w and ch < 0.18 * h)
        if use_crop:
            pad_x = max(cw * 2, 85)
            pad_y = max(ch * 2, 85)
            rx0 = max(0, int(cam_cx - pad_x))
            ry0 = max(0, int(cam_cy - pad_y))
            rx1 = min(w, int(cam_cx + pad_x))
            ry1 = min(h, int(cam_cy + pad_y))
            crop_det = cv2.FaceDetectorYN.create(yunet_path, "", (rx1 - rx0, ry1 - ry0), 0.55, 0.3, 5000)
        else:
            rx0, ry0, rx1, ry1 = 0, 0, w, h
            crop_det = detector

        def _load_frame(fi: int):
            fr = cv2.imread(frame_paths[fi])
            if fr is None:
                return fi, None, None
            roi = np.ascontiguousarray(fr[ry0:ry1, rx0:rx1]) if use_crop else fr
            return fi, fr, roi

        prev_mouth: Optional[np.ndarray] = None
        prev_idx: int = -10
        diffs: List[float] = []
        cam_count = 0

        batch_sz = 16
        batches = [active_indices[k:k + batch_sz] for k in range(0, len(active_indices), batch_sz)]
        with ThreadPoolExecutor(max_workers=2) as io_pool:
            next_loaded = io_pool.submit(lambda idxs: [_load_frame(j) for j in idxs], batches[0]) if batches else None
            for bi in range(len(batches)):
                loaded_batch = next_loaded.result()
                if bi + 1 < len(batches):
                    next_loaded = io_pool.submit(lambda idxs: [_load_frame(j) for j in idxs], batches[bi + 1])

                for i, fr, roi in loaded_batch:
                    if fr is None or roi is None:
                        prev_mouth = None
                        continue

                    rh, rw = roi.shape[:2]
                    if not use_crop and (rw, rh) != (w, h):
                        w, h = rw, rh
                        crop_det.setInputSize((w, h))

                    _, faces = crop_det.detect(roi)
                    best_box = None
                    best_fc = None
                    best_d = 1e9
                    n_det = 0
                    if faces is not None:
                        for fc in faces:
                            bx = int(fc[0]) + rx0
                            by = int(fc[1]) + ry0
                            bw = int(fc[2])
                            bh = int(fc[3])
                            if bw <= 8 or bh <= 8:
                                continue
                            n_det += 1
                            d = abs((bx + bw * 0.5) - cam_cx) + abs((by + bh * 0.5) - cam_cy)
                            if d < best_d and d <= max_dist:
                                best_d = d
                                best_box = (bx, by, bw, bh)
                                fc_full = fc.copy()
                                if use_crop:
                                    fc_full[0:4:2] += rx0
                                    fc_full[1:4:2] += ry0
                                    for li in range(4, 14, 2):
                                        fc_full[li] += rx0
                                        fc_full[li + 1] += ry0
                                best_fc = fc_full

                    if i < len(visual_frames) and (not use_crop or visual_frames[i].num_faces == 0):
                        visual_frames[i].num_faces = max(visual_frames[i].num_faces, n_det)

                    if best_box is None:
                        prev_mouth = None
                        continue

                    if recognizer is not None and streamer_emb is not None and n_det > 1:
                        try:
                            aligned = recognizer.alignCrop(fr, best_fc)
                            feat = recognizer.feature(aligned).flatten()
                            nrm = float(np.linalg.norm(feat))
                            if nrm > 1e-6 and float(np.dot(feat / nrm, streamer_emb)) < 0.20:
                                prev_mouth = None
                                continue
                        except Exception:
                            pass

                    cam_count += 1
                    vf = visual_frames[i]
                    vf.facecam_present = True
                    vf.facecam_box = best_box

                    mouth = _aligned_lower_face_crop(fr, best_box)
                    if mouth is not None and prev_mouth is not None and (i - prev_idx) == 1:
                        motion = float(np.mean(np.abs(mouth - prev_mouth)))
                        vf.mouth_motion = motion
                        diffs.append(motion)
                    prev_mouth = mouth
                    prev_idx = i

        # Adaptive threshold anchored above stream's quiet baseline (min 0.22).
        # When scanning only speech-padded frames, quiet gaps occupy a smaller share (~15%)
        # than on full silent+speech timelines (~25%).
        quiet_pct = 15.0 if speech_spans else 25.0
        if diffs:
            quiet_base = float(np.percentile(diffs, quiet_pct))
            thr = max(0.22, quiet_base * 1.35)
        else:
            thr = 0.22

        moving_cnt = 0
        for vf in visual_frames:
            if vf.facecam_present and vf.mouth_motion >= thr:
                vf.mouth_moving = True
                moving_cnt += 1

        logger.info(
            f"S1 Faces: cam={cam_box}, speech_frames={len(active_indices)}/{len(frame_paths)}, "
            f"present={cam_count}, mouth_thr={thr:.3f}, moving_frames={moving_cnt}"
        )
        return {
            "facecam_box": cam_box,
            "speech_frames_scanned": len(active_indices),
            "frames_with_facecam": cam_count,
            "mouth_threshold": round(thr, 3),
            "mouth_moving_frames": moving_cnt,
        }
    finally:
        del detector, recognizer
        gc.collect()
