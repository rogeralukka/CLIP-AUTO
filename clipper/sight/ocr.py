"""S4 On-Screen Game Subtitle & Text OCR (RapidOCR PP-OCRv4 ONNX).

Samples frames aligned to spoken utterances (avoiding redundant scans of silent
gameplay), masks the facecam box and bottom timer bar, and fuzzy-matches OCR
text against utterance transcripts (handling dropped spaces in game fonts).
"""
from __future__ import annotations

import gc
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import cv2

from .models import VisualFrame

logger = logging.getLogger("clipper.sight.ocr")

_STOPWORDS = {"the", "a", "an", "to", "of", "in", "is", "it", "and", "or", "for", "on", "bro", "chat", "yo"}


def _compact_norm(text: str) -> str:
    """Lowercase alphanumeric string with all spaces/punctuation stripped."""
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


def _word_tokens(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9']+", str(text or "").lower()) if len(w) >= 2]


def match_subtitle_to_utterance(
    ocr_texts: List[str],
    utt_text: str,
) -> Tuple[bool, float, str]:
    """Check whether any on-screen OCR lines match the spoken utterance words.

    Returns (matched, confidence_score, matched_ocr_text).
    Guards against single-word false positives ("Bro", "Alright", "Yes").
    """
    if not ocr_texts or not utt_text:
        return False, 0.0, ""

    utt_compact = _compact_norm(utt_text)
    utt_words = _word_tokens(utt_text)
    if len(utt_compact) < 8 or len(utt_words) < 2:
        return False, 0.0, ""

    # Join OCR detections (e.g. multi-line subtitle lines) in addition to testing each line
    candidates = list(ocr_texts) + [" ".join(ocr_texts)]
    best_score = 0.0
    best_line = ""

    for cand in candidates:
        cand_compact = _compact_norm(cand)
        if len(cand_compact) < 8:
            continue

        # 1. Exact compact containment (handles "Thisisyourhouse" vs "This is your house")
        if utt_compact in cand_compact or cand_compact in utt_compact:
            overlap_len = min(len(utt_compact), len(cand_compact))
            if overlap_len >= 10:
                score = overlap_len / max(min(len(utt_compact), len(cand_compact)), 1)
                if overlap_len >= 12 or score >= 0.85:
                    if score > best_score:
                        best_score = max(0.85, score)
                        best_line = cand

        # 2. Longest contiguous matching block (handles partial OCR line + long Whisper merge)
        sm = SequenceMatcher(None, utt_compact, cand_compact, autojunk=False)
        block = sm.find_longest_match(0, len(utt_compact), 0, len(cand_compact))
        if block.size >= 14:
            cov = block.size / max(min(len(utt_compact), len(cand_compact)), 1)
            if cov >= 0.55 and cov > best_score:
                best_score = cov
                best_line = cand

        # 3. Fuzzy overall ratio when strings are comparable lengths
        if abs(len(utt_compact) - len(cand_compact)) <= max(len(utt_compact), len(cand_compact)) * 0.65:
            ratio = sm.ratio()
            if ratio >= 0.68 and min(len(utt_compact), len(cand_compact)) >= 12 and ratio > best_score:
                best_score = ratio
                best_line = cand

    return (best_score >= 0.55 and bool(best_line)), round(best_score, 3), best_line[:120]


def run_subtitle_ocr(
    frame_paths: List[str],
    visual_frames: List[VisualFrame],
    utterances: List[Any],
    fps: float = 2.0,
    max_workers: int = 4,
) -> Dict[int, List[str]]:
    """Run RapidOCR on deduplicated utterance frames and match each utterance.

    Returns mapping `{utt_index: matched_ocr_texts}` and populates `visual_frames[fi].ocr_texts`.
    """
    if not frame_paths or not utterances:
        return {}

    from rapidocr_onnxruntime import RapidOCR

    n_frames = len(frame_paths)
    utt_to_frame_indices: Dict[int, List[int]] = {}
    unique_frame_indices: List[int] = []
    seen_f = set()

    for ui, u in enumerate(utterances):
        # Skip single tiny exclamations (< 2 words or < 8 alphanumeric chars)
        if len(_compact_norm(getattr(u, "text", ""))) < 8 or len(_word_tokens(getattr(u, "text", ""))) < 2:
            continue
        s_t = float(u.start)
        e_t = float(u.end)
        dur = e_t - s_t
        sample_ts = [(s_t + e_t) * 0.5]
        if dur > 3.5:
            sample_ts.extend([s_t + dur * 0.25, s_t + dur * 0.75])
        f_idxs = []
        for ts in sample_ts:
            fi = min(n_frames - 1, max(0, int(round(ts * fps))))
            f_idxs.append(fi)
            if fi not in seen_f:
                seen_f.add(fi)
                unique_frame_indices.append(fi)
        utt_to_frame_indices[ui] = f_idxs

    if not unique_frame_indices:
        return {}

    unique_frame_indices.sort()
    n_workers = min(max_workers, max(1, len(unique_frame_indices)))
    ocrs = [RapidOCR(use_cls=False, intra_op_num_threads=2) for _ in range(n_workers)]
    ocr_by_frame: Dict[int, List[str]] = {}

    def _ocr_one(item: Tuple[int, int]) -> Tuple[int, List[str]]:
        worker_slot, fi = item
        fr = cv2.imread(frame_paths[fi])
        if fr is None:
            return fi, []
        h, w = fr.shape[:2]
        # Mask out streamer facecam so shirt text / camera overlay isn't treated as subtitle
        fc_box = visual_frames[fi].facecam_box if fi < len(visual_frames) else None
        if fc_box is not None:
            fx, fy, fw, fh = fc_box
            x0, y0 = max(0, fx - int(0.6 * fw)), max(0, fy - int(0.4 * fh))
            x1, y1 = min(w, fx + int(1.6 * fw)), min(h, fy + int(1.8 * fh))
            fr[y0:y1, x0:x1] = 0
        # Exclude bottom-most 7% HUD timer bar ("TIME PLAYED")
        crop = fr[:int(0.93 * h), :]
        res, _ = ocrs[worker_slot](crop, use_cls=False)
        lines = [str(r[1]).strip() for r in (res or []) if r and len(r) >= 2 and str(r[1]).strip()]
        return fi, lines

    try:
        logger.info(f"S4 RapidOCR: scanning {len(unique_frame_indices)} utterance frames ({n_workers} workers)...")
        tasks = [(idx % n_workers, fi) for idx, fi in enumerate(unique_frame_indices)]
        if n_workers == 1:
            results = [_ocr_one(t) for t in tasks]
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                results = list(pool.map(_ocr_one, tasks))

        for fi, lines in results:
            ocr_by_frame[fi] = lines
            if fi < len(visual_frames):
                visual_frames[fi].ocr_texts = lines

        matched_by_utt: Dict[int, List[str]] = {}
        for ui, f_idxs in utt_to_frame_indices.items():
            combined: List[str] = []
            for fi in f_idxs:
                combined.extend(ocr_by_frame.get(fi, []))
            if combined:
                matched_by_utt[ui] = combined

        logger.info(f"S4 RapidOCR: scanned {len(ocr_by_frame)} frames, {sum(1 for v in ocr_by_frame.values() if v)} had text.")
        return matched_by_utt
    finally:
        for eng in ocrs:
            del eng
        ocrs.clear()
        gc.collect()
