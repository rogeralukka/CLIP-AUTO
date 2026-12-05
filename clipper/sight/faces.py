"""S1 Facecam, Face Identity & Mouth Movement Analysis (YuNet + SFace).

Identifies the persistent streamer facecam region across the timeline (reusing
clipper.facecam clustering), verifies identity consistency with OpenCV SFace,
and measures aligned lower-face (mouth) movement per timestamp relative to the
stream's quiet facecam baseline.
"""
from __future__ import annotations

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


def run_face_analysis(
    frame_paths: List[str],
    visual_frames: List[VisualFrame],
    yunet_path: str = DEFAULT_YUNET_PATH,
    sface_path: str = DEFAULT_SFACE_PATH,
) -> Dict[str, Any]:
    """Run YuNet face detection + SFace verification + mouth motion over 2 fps frames."""
    if not frame_paths or not os.path.isfile(yunet_path):
        logger.warning(f"YuNet model missing or no frames ({yunet_path}); skipping S1 face analysis.")
        return {"facecam_box": None, "frames_with_facecam": 0, "mouth_moving_frames": 0}

    sample0 = cv2.imread(frame_paths[0])
    if sample0 is None:
        return {"facecam_box": None, "frames_with_facecam": 0, "mouth_moving_frames": 0}
    h, w = sample0.shape[:2]

    detector = cv2.FaceDetectorYN.create(yunet_path, "", (w, h), 0.55, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(sface_path, "") if os.path.isfile(sface_path) else None

    per_frame_faces: List[List[Tuple[Tuple[int, int, int, int], np.ndarray]]] = []
    flat_dets: List[Tuple[int, Tuple[int, int, int, int], float]] = []

    try:
        for i, p in enumerate(frame_paths):
            fr = cv2.imread(p)
            if fr is None:
                per_frame_faces.append([])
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
            per_frame_faces.append(cur_list)
            if i < len(visual_frames):
                visual_frames[i].num_faces = len(cur_list)

        cam_box = _pick_streamer_cluster(flat_dets, w, h, len(frame_paths))
        if cam_box is None:
            return {"facecam_box": None, "frames_with_facecam": 0, "mouth_moving_frames": 0}

        cx, cy, cw, ch = cam_box
        cam_cx, cam_cy = cx + cw * 0.5, cy + ch * 0.5
        max_dist = max(cw, ch, 40) * 1.8

        # Build canonical SFace identity vector for streamer facecam from 25 samples
        streamer_emb: Optional[np.ndarray] = None
        if recognizer is not None:
            embs = []
            step = max(1, len(frame_paths) // 30)
            for i in range(0, len(frame_paths), step):
                if len(embs) >= 25:
                    break
                best_fc = None
                best_d = 1e9
                for box, fc in per_frame_faces[i]:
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

        # Track streamer facecam + mouth patch per frame
        prev_mouth: Optional[np.ndarray] = None
        prev_idx: int = -10
        diffs: List[float] = []
        cam_count = 0

        for i, p in enumerate(frame_paths):
            best_box = None
            best_fc = None
            best_d = 1e9
            for box, fc in per_frame_faces[i]:
                bx, by, bw, bh = box
                d = abs((bx + bw * 0.5) - cam_cx) + abs((by + bh * 0.5) - cam_cy)
                if d < best_d and d <= max_dist:
                    best_d = d
                    best_box = box
                    best_fc = fc

            if best_box is None:
                prev_mouth = None
                continue

            fr = cv2.imread(p)
            if fr is None:
                prev_mouth = None
                continue

            # Optional SFace verification if multiple faces crowd the corner
            if recognizer is not None and streamer_emb is not None and len(per_frame_faces[i]) > 1:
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

        # Adaptive threshold anchored above stream's own quiet baseline (min 0.22)
        if diffs:
            quiet_base = float(np.percentile(diffs, 25))
            thr = max(0.22, quiet_base * 1.35)
        else:
            thr = 0.22

        moving_cnt = 0
        for vf in visual_frames:
            if vf.facecam_present and vf.mouth_motion >= thr:
                vf.mouth_moving = True
                moving_cnt += 1

        logger.info(
            f"S1 Faces: cam={cam_box}, present={cam_count}/{len(frame_paths)}, "
            f"mouth_thr={thr:.3f}, moving_frames={moving_cnt}"
        )
        return {
            "facecam_box": cam_box,
            "frames_with_facecam": cam_count,
            "mouth_threshold": round(thr, 3),
            "mouth_moving_frames": moving_cnt,
        }
    finally:
        del detector, recognizer
        gc.collect()
