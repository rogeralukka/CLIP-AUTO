"""H4 Voice Gallery and Streamer Identification.

Manages persistent speaker embeddings in data/voices/<name>.npy.
Features:
- Enrolls the main streamer only when the caller says whose stream it is (auto_enroll).
- Matches speakers to the gallery by ECAPA cosine score with a threshold and a
  lead-over-second-best margin (see DEFAULT_MATCH_THRESHOLD).
- Assigns stable names: enrolled names (SPEED, KAI), or GUEST_A/B, GAME_VOICE_1/2.
- Respects data/voices/names.json user renames.
"""
from __future__ import annotations

import os
import json
import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .models import SpeakerTurn, Utterance

logger = logging.getLogger("clipper.hearing.gallery")

VOICES_DIR = "data/voices"
NAMES_MAP_FILE = os.path.join(VOICES_DIR, "names.json")


def load_voice_gallery(gallery_dir: str = VOICES_DIR) -> Dict[str, np.ndarray]:
    """Load all enrolled speaker embeddings from data/voices/*.npy"""
    os.makedirs(gallery_dir, exist_ok=True)
    gallery = {}
    for fname in sorted(os.listdir(gallery_dir)):
        if fname.endswith(".npy"):
            name = os.path.splitext(fname)[0]
            try:
                emb = np.load(os.path.join(gallery_dir, fname))
                if emb.ndim > 1:
                    emb = np.mean(emb, axis=0)
                norm = np.linalg.norm(emb)
                if norm > 1e-6:
                    emb = emb / norm
                gallery[name] = emb
            except Exception as e:
                logger.warning(f"Failed to load voice profile {fname}: {e}")
    return gallery


def load_user_name_mappings(names_file: str = NAMES_MAP_FILE) -> Dict[str, str]:
    """Load manual rename overrides from data/voices/names.json"""
    if os.path.isfile(names_file):
        try:
            with open(names_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read {names_file}: {e}")
    return {}


def enroll_streamer_if_missing(
    streamer_name: str,
    streamer_embedding: np.ndarray,
    gallery_dir: str = VOICES_DIR
) -> str:
    """Save enrolled streamer embedding if not already present."""
    os.makedirs(gallery_dir, exist_ok=True)
    target_path = os.path.join(gallery_dir, f"{streamer_name}.npy")
    if not os.path.isfile(target_path):
        np.save(target_path, streamer_embedding)
        logger.info(f"Auto-enrolled streamer '{streamer_name}' to {target_path}")
    return target_path


# ECAPA (VoxCeleb) cosine scores for the same person across different recordings
# usually land around 0.4-0.75, and Demucs-separated vocals over game audio score
# lower still. The old 0.70 cut-off turned the real streamer into GUEST_A on most
# streams. These are starting values; config `hearing.voice_match_threshold` /
# `hearing.voice_match_margin` override them once real pairs have been checked.
DEFAULT_MATCH_THRESHOLD = 0.45
DEFAULT_MATCH_MARGIN = 0.08


def _match_threshold() -> Tuple[float, float]:
    try:
        from ..config import load_config
        h = (load_config() or {}).get("hearing", {}) or {}
        return (float(h.get("voice_match_threshold", DEFAULT_MATCH_THRESHOLD)),
                float(h.get("voice_match_margin", DEFAULT_MATCH_MARGIN)))
    except Exception:
        return DEFAULT_MATCH_THRESHOLD, DEFAULT_MATCH_MARGIN


def match_gallery(
    emb: Optional[np.ndarray],
    gallery: Dict[str, np.ndarray],
    threshold: float,
    margin: float,
) -> Tuple[Optional[str], float]:
    """Return (name, score) of the gallery voice this embedding belongs to, or (None, best).

    A match needs the best score >= threshold AND a clear lead (`margin`) over the
    second-best voice, so two similar-sounding enrolled voices never get mixed up.
    """
    if emb is None or not gallery:
        return None, -1.0
    n = np.linalg.norm(emb)
    if n <= 1e-6:
        return None, -1.0
    emb = emb / n
    scored = sorted(((float(np.dot(emb, g)), name) for name, g in gallery.items()), reverse=True)
    best, name = scored[0]
    second = scored[1][0] if len(scored) > 1 else -1.0
    if best >= threshold and best - second >= margin:
        return name, best
    return None, best


def identify_speakers(
    turns: List[SpeakerTurn],
    speaker_embeddings: Dict[str, np.ndarray],
    default_streamer: str = "SPEED",
    similarity_threshold: Optional[float] = None,
    gallery_dir: str = VOICES_DIR,
    margin: Optional[float] = None,
    auto_enroll: bool = False,
    matched_gallery_speakers: Optional[set] = None,
) -> Dict[str, str]:
    """Match clustered speakers to the voice gallery or assign stable VOICE/GAME labels.

    - Preserves 'UNSURE' labels assigned to isolated short spans.
    - Matches big clusters (>= 10s) against the gallery with (threshold, margin).
    - Re-checks tiny clusters (< 10s) against both the gallery and big clusters
      using cosine >= 0.30, joining the nearest match unless distinct (< 0.30).
    - Records resolved names that came from the gallery in `matched_gallery_speakers`.

    Returns mapping: {raw_speaker_id: resolved_name}.
    """
    thr_cfg, margin_cfg = _match_threshold()
    threshold = thr_cfg if similarity_threshold is None else similarity_threshold
    margin = margin_cfg if margin is None else margin

    gallery = load_voice_gallery(gallery_dir)
    user_names = load_user_name_mappings(os.path.join(gallery_dir, "names.json"))

    durations: Dict[str, float] = {}
    for t in turns:
        durations[t.speaker] = durations.get(t.speaker, 0.0) + (t.end - t.start)

    def mostly_media(spk: str) -> bool:
        spk_turns = [t for t in turns if t.speaker == spk]
        media = sum(1 for t in spk_turns if t.live_media == "media")
        return bool(spk_turns) and media > len(spk_turns) * 0.5

    resolved: Dict[str, str] = {}
    if "UNSURE" in durations:
        resolved["UNSURE"] = "UNSURE"

    real_speakers = [
        s for s in sorted(durations.keys(), key=lambda s: (-durations[s], s))
        if s != "UNSURE"
    ]
    big_speakers = [s for s in real_speakers if durations[s] >= 10.0]
    small_speakers = [s for s in real_speakers if durations[s] < 10.0]

    # If all speakers in a tiny synthetic test clip are < 10s, treat them normally
    if not big_speakers:
        big_speakers = real_speakers
        small_speakers = []

    guest_idx = 0
    game_idx = 1
    streamer_named = False
    big_embs: Dict[str, np.ndarray] = {}

    for spk in big_speakers:
        emb = speaker_embeddings.get(spk)
        name, score = match_gallery(emb, gallery, threshold, margin)
        if name:
            final_name = name
            streamer_named = streamer_named or name == default_streamer
            if matched_gallery_speakers is not None:
                matched_gallery_speakers.add(final_name)
        elif mostly_media(spk):
            final_name = f"GAME_VOICE_{game_idx}"
            game_idx += 1
        elif not streamer_named and emb is not None:
            if auto_enroll and default_streamer not in gallery:
                enroll_streamer_if_missing(default_streamer, emb, gallery_dir)
                gallery[default_streamer] = emb / max(np.linalg.norm(emb), 1e-6)
                final_name = default_streamer
                if matched_gallery_speakers is not None:
                    matched_gallery_speakers.add(final_name)
            else:
                final_name = "STREAMER"
            streamer_named = True
        else:
            final_name = f"VOICE_{chr(ord('A') + guest_idx)}" if guest_idx < 26 else f"VOICE_{guest_idx + 1}"
            guest_idx += 1

        if final_name in user_names:
            final_name = user_names[final_name]
        resolved[spk] = final_name
        if emb is not None:
            n = np.linalg.norm(emb)
            if n > 1e-6:
                big_embs[spk] = emb / n
        logger.debug(f"{spk}: {final_name} (best gallery score {score:.2f})")

    # Re-check every cluster < 10s against gallery and against big clusters (>= 0.30)
    small_join_threshold = 0.30
    for spk in small_speakers:
        emb = speaker_embeddings.get(spk)
        final_name = None
        best_sim = -1.0

        if emb is not None and np.linalg.norm(emb) > 1e-6:
            u_emb = emb / np.linalg.norm(emb)
            # Check gallery at >= 0.30 (with margin if multiple gallery profiles)
            gal_name, gal_score = match_gallery(u_emb, gallery, small_join_threshold, margin)
            # Check big clusters at >= 0.30
            best_big_spk, best_big_sim = None, -1.0
            for b_spk, b_emb in big_embs.items():
                sim = float(np.dot(u_emb, b_emb))
                if sim > best_big_sim:
                    best_big_sim = sim
                    best_big_spk = b_spk

            if gal_name and gal_score >= best_big_sim:
                final_name = gal_name
                best_sim = gal_score
                if matched_gallery_speakers is not None:
                    matched_gallery_speakers.add(final_name)
            elif best_big_spk is not None and best_big_sim >= small_join_threshold:
                final_name = resolved[best_big_spk]
                best_sim = best_big_sim
                if matched_gallery_speakers is not None and final_name in matched_gallery_speakers:
                    matched_gallery_speakers.add(final_name)

        if final_name is None:
            if mostly_media(spk):
                final_name = f"GAME_VOICE_{game_idx}"
                game_idx += 1
            else:
                final_name = f"VOICE_{chr(ord('A') + guest_idx)}" if guest_idx < 26 else f"VOICE_{guest_idx + 1}"
                guest_idx += 1

        if final_name in user_names:
            final_name = user_names[final_name]
        resolved[spk] = final_name
        logger.debug(f"{spk} (<10s): {final_name} (best join sim {best_sim:.2f})")

    for t in turns:
        if t.speaker in resolved:
            t.speaker = resolved[t.speaker]
        else:
            final_name = f"VOICE_{chr(ord('A') + guest_idx)}" if guest_idx < 26 else f"VOICE_{guest_idx + 1}"
            guest_idx += 1
            if final_name in user_names:
                final_name = user_names[final_name]
            resolved[t.speaker] = final_name
            t.speaker = final_name

    return resolved


def _extract_voiced_audio(
    start_s: float,
    end_s: float,
    y_voc: np.ndarray,
    sr: int,
    speech_spans: Optional[List[Tuple[float, float]]] = None,
) -> np.ndarray:
    """Concatenate VAD-voiced audio inside [start_s, end_s] (or whole slice if no VAD spans)."""
    s_i = max(0, int(start_s * sr))
    e_i = min(len(y_voc), int(end_s * sr))
    if e_i <= s_i:
        return np.zeros(0, dtype=np.float32)
    if not speech_spans:
        return y_voc[s_i:e_i]
    parts = []
    for vs, ve in speech_spans:
        if ve <= start_s:
            continue
        if vs >= end_s:
            break
        ov_s = max(start_s, vs)
        ov_e = min(end_s, ve)
        if ov_e > ov_s:
            a = max(0, int(ov_s * sr))
            b = min(len(y_voc), int(ov_e * sr))
            if b > a:
                parts.append(y_voc[a:b])
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts)


def rescore_utterances_against_gallery(
    utterances: List[Utterance],
    y_voc: Optional[np.ndarray],
    sr: int,
    extractor: Any,
    speech_spans: Optional[List[Tuple[float, float]]] = None,
    target_name: str = "SPEED",
    gallery_dir: str = VOICES_DIR,
    direct_threshold: Optional[float] = None,
    neighbor_threshold: float = 0.30,
    neighbor_gap_s: float = 3.0,
    min_voiced_s: float = 0.8,
    matched_gallery_speakers: Optional[set] = None,
    audit_target: bool = False,
) -> Dict[str, Any]:
    """Re-score each UNSURE and VOICE_* utterance individually against `target_name`.

    Mixed clusters drag their mean ECAPA centroid below threshold. Scoring each
    utterance on its own voiced frames (>= min_voiced_s) recovers Speed lines:
      - score >= direct_threshold (default voice_match_threshold 0.38) -> target_name
      - score >= neighbor_threshold (0.30) AND nearest utterance on either side
        within neighbor_gap_s (3.0s) is target_name -> target_name
    Also reports per-cluster >= direct_threshold percentages before relabeling.
    """
    thr_cfg, _ = _match_threshold()
    direct_thr = thr_cfg if direct_threshold is None else direct_threshold

    gallery = load_voice_gallery(gallery_dir)
    if not utterances or y_voc is None or extractor is None or target_name not in gallery:
        return {"target": target_name, "rescored": 0, "promoted_direct": 0, "promoted_neighbor": 0, "clusters": {}}

    target_emb = gallery[target_name]
    min_samples = int(min_voiced_s * sr)

    sorted_utts = sorted(utterances, key=lambda u: (u.start, u.end, u.text))
    scores: Dict[int, float] = {}
    orig_speakers: Dict[int, str] = {i: u.speaker for i, u in enumerate(sorted_utts)}

    # Compute ECAPA similarity against target_name for all utterances >= min_audit_s
    # (audit scores help downstream music/sight checks detect misattributed lines),
    # while relabeling promotion still only considers UNSURE and VOICE_* >= min_voiced_s.
    min_audit_samples = int(min(0.5, min_voiced_s) * sr)
    for i, u in enumerate(sorted_utts):
        is_ambig = (u.speaker == "UNSURE" or u.speaker.startswith("VOICE_"))
        if not is_ambig and not audit_target:
            continue
        voiced = _extract_voiced_audio(u.start, u.end, y_voc, sr, speech_spans)
        req_samples = min_samples if is_ambig else min_audit_samples
        if len(voiced) < req_samples:
            continue
        emb = extractor.extract_embedding(voiced)
        if emb is None:
            continue
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-6:
            continue
        sim = float(np.dot(emb / norm, target_emb))
        u.ecapa_score = round(sim, 3)
        if is_ambig and len(voiced) >= min_samples:
            scores[i] = sim

    # Per-cluster breakdown prior to relabeling (how much of each VOICE_x is actually Speed)
    cluster_stats: Dict[str, Dict[str, Any]] = {}
    for i, u in enumerate(sorted_utts):
        spk = orig_speakers[i]
        if not spk.startswith("VOICE_") and spk != "UNSURE":
            continue
        st = cluster_stats.setdefault(spk, {"total": 0, "scored": 0, "ge_direct": 0, "pct_scored_ge_direct": 0.0, "pct_all_ge_direct": 0.0})
        st["total"] += 1
        if i in scores:
            st["scored"] += 1
            if scores[i] >= direct_thr:
                st["ge_direct"] += 1
    for spk, st in cluster_stats.items():
        if st["scored"] > 0:
            st["pct_scored_ge_direct"] = round(st["ge_direct"] / st["scored"] * 100.0, 1)
        if st["total"] > 0:
            st["pct_all_ge_direct"] = round(st["ge_direct"] / st["total"] * 100.0, 1)

    promoted_direct = 0
    for i, sc in scores.items():
        if sc >= direct_thr:
            u = sorted_utts[i]
            u.speaker = target_name
            u.live_media = "live"
            u.live_media_confidence = "voice"
            for wd in getattr(u, "words", None) or []:
                wd["spk"] = target_name
                wd["lm"] = "live"
                wd["lm_conf"] = "voice"
            promoted_direct += 1

    # Neighbor rescue: nearest utterance within neighbor_gap_s on either side is target_name
    promoted_neighbor = 0
    changed = True
    while changed:
        changed = False
        for i, sc in scores.items():
            u = sorted_utts[i]
            if u.speaker == target_name or sc < neighbor_threshold:
                continue
            candidates: List[Tuple[float, Utterance]] = []
            if i > 0:
                gap_l = u.start - sorted_utts[i - 1].end
                if 0.0 <= gap_l <= neighbor_gap_s:
                    candidates.append((gap_l, sorted_utts[i - 1]))
            if i + 1 < len(sorted_utts):
                gap_r = sorted_utts[i + 1].start - u.end
                if 0.0 <= gap_r <= neighbor_gap_s:
                    candidates.append((gap_r, sorted_utts[i + 1]))
            if candidates:
                candidates.sort(key=lambda p: p[0])
                nearest_u = candidates[0][1]
                if nearest_u.speaker == target_name:
                    u.speaker = target_name
                    u.live_media = "live"
                    u.live_media_confidence = "voice"
                    for wd in getattr(u, "words", None) or []:
                        wd["spk"] = target_name
                        wd["lm"] = "live"
                        wd["lm_conf"] = "voice"
                    promoted_neighbor += 1
                    changed = True

    if matched_gallery_speakers is not None and (promoted_direct > 0 or promoted_neighbor > 0):
        matched_gallery_speakers.add(target_name)

    return {
        "target": target_name,
        "direct_threshold": direct_thr,
        "neighbor_threshold": neighbor_threshold,
        "rescored": len(scores),
        "promoted_direct": promoted_direct,
        "promoted_neighbor": promoted_neighbor,
        "clusters": cluster_stats,
    }
