"""S4 On-Screen Game Subtitle & Text OCR (RapidOCR PP-OCRv4 ONNX).

Samples frames aligned strictly to spoken utterance spans (+/-0.5s), crops only
to the horizontal subtitle bands (masking facecam and middle HUD overlays),
skips static unchanged subtitle bands across consecutive frames (reusing the
prior OCR result), and returns word-level span matches for clean M2 fusion.
"""
from __future__ import annotations

import gc
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .models import VisualFrame

logger = logging.getLogger("clipper.sight.ocr")


def _compact_norm(text: str) -> str:
    """Lowercase alphanumeric string with all spaces/punctuation stripped."""
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


def _word_tokens(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9']+", str(text or "").lower()) if len(w) >= 2]


def tokenize_utterance_words(utt: Any) -> List[Dict[str, Any]]:
    """Return word alignment dicts [{'s','e','w','spk','lm','lm_conf','raw_lm'}].

    Uses preserved Whisper word timestamps when present on `utt.words`, else
    synthesizes proportional timestamps across `[utt.start, utt.end]` from `utt.text.split()`.
    """
    raw_words = getattr(utt, "words", None) or []
    spk = getattr(utt, "speaker", "UNSURE")
    lm = getattr(utt, "live_media", "unknown")
    lmc = getattr(utt, "live_media_confidence", "none")
    raw_lm = getattr(utt, "raw_sound_live_media", None)

    if raw_words:
        out = []
        for wd in raw_words:
            w_txt = str(wd.get("w", ""))
            if not w_txt.strip():
                continue
            out.append({
                "s": float(wd.get("s", utt.start)),
                "e": float(wd.get("e", utt.end)),
                "w": w_txt,
                "spk": str(wd.get("spk", spk)),
                "lm": str(wd.get("lm", lm)),
                "lm_conf": str(wd.get("lm_conf", lmc)),
                "raw_lm": wd.get("raw_lm", raw_lm),
            })
        if out:
            return out

    parts = [p for p in str(getattr(utt, "text", "") or "").split() if p]
    if not parts:
        return []
    s_t = float(getattr(utt, "start", 0.0))
    e_t = float(getattr(utt, "end", s_t))
    dur = max(e_t - s_t, 0.0)
    weights = [max(len(p), 1) for p in parts]
    tot_w = max(sum(weights), 1)
    out = []
    cur = s_t
    for idx, (p, wt) in enumerate(zip(parts, weights)):
        nxt = e_t if idx == len(parts) - 1 else (cur + dur * (wt / tot_w))
        out.append({
            "s": cur, "e": nxt, "w": (" " + p if idx > 0 else p),
            "spk": spk, "lm": lm, "lm_conf": lmc, "raw_lm": raw_lm,
        })
        cur = nxt
    return out


def _dedup_ordered_texts(ocr_texts: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for t in ocr_texts:
        s = str(t or "").strip()
        key = _compact_norm(s)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def find_subtitle_word_spans(
    ocr_texts: List[str],
    utt_tokens: List[Dict[str, Any]],
) -> List[Tuple[int, int, float, str]]:
    """Align OCR subtitle strings to inclusive word-index spans in `utt_tokens`.

    Returns merged non-overlapping list of `(w_start, w_end, score, matched_ocr_text)`.
    """
    if not ocr_texts or not utt_tokens:
        return []

    tok_norms: List[str] = [_compact_norm(t["w"]) for t in utt_tokens]
    tok_char_spans: List[Tuple[int, int]] = []
    pos = 0
    for nm in tok_norms:
        tok_char_spans.append((pos, pos + len(nm)))
        pos += len(nm)
    utt_compact = "".join(tok_norms)
    non_empty_tok_cnt = sum(1 for nm in tok_norms if nm)
    if len(utt_compact) < 8 or non_empty_tok_cnt < 2:
        return []

    ordered = _dedup_ordered_texts(ocr_texts)
    if not ordered:
        return []
    candidates = ordered + ([" ".join(ordered)] if len(ordered) > 1 else [])

    raw_spans: List[Tuple[int, int, float, str]] = []
    for cand in candidates:
        cand_compact = _compact_norm(cand)
        if len(cand_compact) < 8:
            continue

        sm = SequenceMatcher(None, utt_compact, cand_compact, autojunk=False)
        blocks = [b for b in sm.get_matching_blocks() if b.size > 0]
        if not blocks:
            continue

        # Group nearby matching blocks across minor punctuation/OCR character typos
        groups: List[Tuple[int, int, int, int, int]] = []
        cur_ua, cur_ca, sz0 = blocks[0]
        cur_ub, cur_cb, cur_m = cur_ua + sz0, cur_ca + sz0, sz0
        for b in blocks[1:]:
            u_gap = b.a - cur_ub
            c_gap = b.b - cur_cb
            if 0 <= u_gap <= 5 and 0 <= c_gap <= 6:
                cur_ub = b.a + b.size
                cur_cb = b.b + b.size
                cur_m += b.size
            else:
                groups.append((cur_ua, cur_ub, cur_ca, cur_cb, cur_m))
                cur_ua, cur_ca, sz0 = b.a, b.b, b.size
                cur_ub, cur_cb, cur_m = cur_ua + sz0, cur_ca + sz0, sz0
        groups.append((cur_ua, cur_ub, cur_ca, cur_cb, cur_m))

        for ua, ub, ca, cb, m_sum in groups:
            if m_sum < 10:
                continue
            u_span_len = max(ub - ua, 1)
            c_span_len = max(cb - ca, 1)
            u_cov = m_sum / u_span_len
            c_cov = m_sum / c_span_len
            cand_cov = m_sum / max(len(cand_compact), 1)
            if u_cov < 0.72 or c_cov < 0.70:
                continue
            if cand_cov < 0.35 and m_sum < 14:
                continue

            matched_toks = [
                wi for wi, (c0, c1) in enumerate(tok_char_spans)
                if c1 > c0 and (min(ub, c1) - max(ua, c0)) >= max(1, (c1 - c0 + 1) // 2)
            ]
            if len(matched_toks) < 2:
                continue
            w0, w1 = matched_toks[0], matched_toks[-1]
            # Include trailing punctuation-only token right after w1
            while w1 + 1 < len(utt_tokens) and not tok_norms[w1 + 1]:
                w1 += 1
            score = round(min(1.0, (u_cov + c_cov) * 0.5), 3)
            raw_spans.append((w0, w1, score, cand[:120]))

    if not raw_spans:
        return []

    # Merge overlapping or adjacent matched spans (keep highest confidence label)
    raw_spans.sort(key=lambda x: (x[0], -(x[1] - x[0]), -x[2]))
    merged: List[Tuple[int, int, float, str]] = [raw_spans[0]]
    for w0, w1, sc, txt in raw_spans[1:]:
        p0, p1, psc, ptxt = merged[-1]
        if w0 <= p1 + 1:
            if (w1 - w0) > (p1 - p0) or (sc > psc and len(txt) >= len(ptxt)):
                best_sc, best_txt = sc, txt
            else:
                best_sc, best_txt = psc, ptxt
            merged[-1] = (min(p0, w0), max(p1, w1), max(psc, sc), best_txt)
        else:
            merged.append((w0, w1, sc, txt))
    return merged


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
    parts = [p for p in str(utt_text).split() if p]
    if len(_compact_norm(utt_text)) < 8 or len(_word_tokens(utt_text)) < 2:
        return False, 0.0, ""
    fake_toks = [{"s": 0.0, "e": 1.0, "w": p} for p in parts]
    spans = find_subtitle_word_spans(ocr_texts, fake_toks)
    if not spans:
        return False, 0.0, ""
    best = max(spans, key=lambda x: (x[1] - x[0], x[2]))
    return True, best[2], best[3]


def _extract_subtitle_band(
    frame_bgr: np.ndarray,
    facecam_box: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Crop stacked upper-tutorial & lower-dialogue subtitle bands and return bright text mask."""
    h, w = frame_bgr.shape[:2]
    work = frame_bgr
    if facecam_box is not None:
        work = frame_bgr.copy()
        fx, fy, fw, fh = facecam_box
        x0, y0 = max(0, fx - int(0.6 * fw)), max(0, fy - int(0.4 * fh))
        x1, y1 = min(w, fx + int(1.6 * fw)), min(h, fy + int(1.8 * fh))
        work[y0:y1, x0:x1] = 0

    col0, col1 = 0, int(0.94 * w)
    top_y0, top_y1 = int(0.25 * h), int(0.41 * h)
    bot_y0, bot_y1 = int(0.80 * h), int(0.93 * h)

    if top_y1 > top_y0 and bot_y1 > bot_y0:
        top = work[top_y0:top_y1, col0:col1]
        bot = work[bot_y0:bot_y1, col0:col1]
        sep = np.zeros((8, max(col1 - col0, 1), 3), dtype=np.uint8)
        band = np.vstack([top, sep, bot])
    else:
        band = work[:int(0.93 * h), col0:col1]

    # White / yellow crisp subtitle mask in BGR (R>=190, G>=175)
    bright_mask = (band[:, :, 2] >= 190) & (band[:, :, 1] >= 175)
    return band, bright_mask


def run_subtitle_ocr(
    frame_paths: List[str],
    visual_frames: List[VisualFrame],
    utterances: List[Any],
    fps: float = 2.0,
    max_workers: int = 6,
) -> Dict[int, List[str]]:
    """Run RapidOCR on speech-aligned subtitle bands, skipping static/empty frames."""
    if not frame_paths or not utterances:
        return {}

    from rapidocr_onnxruntime import RapidOCR

    n_frames = len(frame_paths)
    utt_to_frame_indices: Dict[int, List[int]] = {}
    sched_set = set()

    for ui, u in enumerate(utterances):
        u_txt = getattr(u, "text", "")
        if len(_compact_norm(u_txt)) < 8 or len(_word_tokens(u_txt)) < 2:
            continue
        s_t = float(u.start)
        e_t = float(u.end)
        dur = max(e_t - s_t, 0.0)
        if dur < 1.2:
            sample_ts = [(s_t + e_t) * 0.5]
        else:
            # Sample every <=0.95s across the utterance so mid-utterance subtitle switches
            # (e.g. 7s turns) are never skipped; consecutive unchanged bands still skip RapidOCR.
            sample_ts = []
            cur_t = s_t + 0.35
            while cur_t < e_t - 0.25:
                sample_ts.append(cur_t)
                cur_t += 0.95
            if not sample_ts or (e_t - 0.35 - sample_ts[-1]) >= 0.45:
                sample_ts.append(max(s_t + 0.2, e_t - 0.35))

        f_idxs: List[int] = []
        for ts in sample_ts:
            fi = min(n_frames - 1, max(0, int(round(ts * fps))))
            if fi not in f_idxs:
                f_idxs.append(fi)
            sched_set.add(fi)
        utt_to_frame_indices[ui] = f_idxs

    if not sched_set:
        return {}

    unique_frame_indices = sorted(sched_set)

    # Pre-filter & deduplicate stacked subtitle bands across consecutive scheduled frames
    ocr_source_of: Dict[int, int] = {}
    frames_to_ocr: List[int] = []
    cached_bands: Dict[int, np.ndarray] = {}
    prev_mask: Optional[np.ndarray] = None
    prev_dil: Optional[np.ndarray] = None
    prev_fi: int = -10
    prev_src_fi: int = -1
    skipped_empty = 0
    skipped_static = 0
    dil_kernel = np.ones((3, 3), dtype=np.uint8)

    for fi in unique_frame_indices:
        fr = cv2.imread(frame_paths[fi])
        if fr is None:
            continue
        fc_box = visual_frames[fi].facecam_box if fi < len(visual_frames) else None
        band, bm = _extract_subtitle_band(fr, facecam_box=fc_box)
        n_bright = int(np.sum(bm))
        if n_bright < 18:
            prev_mask = None
            prev_dil = None
            prev_src_fi = -1
            skipped_empty += 1
            continue
        bm_u8 = bm.astype(np.uint8)
        bm_dil = cv2.dilate(bm_u8, dil_kernel)
        if prev_mask is not None and prev_dil is not None and prev_src_fi >= 0 and (fi - prev_fi) <= 2 and bm.shape == prev_mask.shape:
            diff_px = int(np.sum((bm_u8 & (1 - prev_dil)) + (prev_mask & (1 - bm_dil))))
            if diff_px < 100:
                ocr_source_of[fi] = prev_src_fi
                prev_fi = fi
                skipped_static += 1
                continue
        prev_mask = bm_u8
        prev_dil = bm_dil
        prev_fi = fi
        prev_src_fi = fi
        ocr_source_of[fi] = fi
        cached_bands[fi] = band
        frames_to_ocr.append(fi)

    ocr_by_frame: Dict[int, List[str]] = {}
    if not frames_to_ocr:
        return {}

    n_workers = min(max_workers, max(1, len(frames_to_ocr)))
    ocrs = [
        RapidOCR(use_cls=False, det_limit_side_len=640, det_limit_type="max", intra_op_num_threads=1)
        for _ in range(n_workers)
    ]

    def _ocr_one(item: Tuple[int, int]) -> Tuple[int, List[str]]:
        worker_slot, fi = item
        band = cached_bands.get(fi)
        if band is None:
            return fi, []
        res, _ = ocrs[worker_slot](band, use_cls=False)
        lines = [str(r[1]).strip() for r in (res or []) if r and len(r) >= 2 and str(r[1]).strip()]
        return fi, lines

    try:
        logger.info(
            f"S4 RapidOCR: {len(frames_to_ocr)} unique bands ({len(unique_frame_indices)} sched, "
            f"skipped empty={skipped_empty}, static={skipped_static}) across {n_workers} workers..."
        )
        tasks = [(idx % n_workers, fi) for idx, fi in enumerate(frames_to_ocr)]
        if n_workers == 1:
            results = [_ocr_one(t) for t in tasks]
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                results = list(pool.map(_ocr_one, tasks))

        raw_ocr_map: Dict[int, List[str]] = {fi: lines for fi, lines in results}
        for fi in unique_frame_indices:
            src_fi = ocr_source_of.get(fi)
            lines = raw_ocr_map.get(src_fi, []) if src_fi is not None else []
            ocr_by_frame[fi] = lines
            if fi < len(visual_frames):
                visual_frames[fi].ocr_texts = lines

        matched_by_utt: Dict[int, List[str]] = {}
        for ui, f_idxs in utt_to_frame_indices.items():
            combined: List[str] = []
            for fi in f_idxs:
                combined.extend(ocr_by_frame.get(fi, []))
            dedup = _dedup_ordered_texts(combined)
            if dedup:
                matched_by_utt[ui] = dedup

        logger.info(f"S4 RapidOCR: scanned {len(frames_to_ocr)} bands, {sum(1 for v in raw_ocr_map.values() if v)} had text.")
        return matched_by_utt
    finally:
        cached_bands.clear()
        for eng in ocrs:
            del eng
        ocrs.clear()
        gc.collect()
