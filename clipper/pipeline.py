"""End-to-end clipper pipeline orchestrator with audio-first ingestion and full stream transcription."""
import json
import logging
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .captions import extract_hook_phrase, load_preset, make_ass
from .config import load_config
from .cutter import attach_stream_audio, caption_anchor_y, cut_rough_clip, render_vertical_clip
from .detection import find_moments
from .downloader import (
    download_audio_and_chat,
    download_video_section,
    fetch_youtube_chat,
    get_vod_id,
    is_url,
    is_youtube,
    prepare_input,
    video_height,
)
from .facecam import detect_facecam, merge_known_cams, resolve_layout
from .process_manager import check_cancelled_or_paused, is_job_paused, log_job_message
from .qc import generate_platform_metadata, perform_qc_check
from .transcription import (
    get_transcript_text_in_window,
    slice_transcript,
    transcribe_clip,
    transcribe_full_audio,
)
from .utils import get_ffmpeg_path, setup_cuda_dlls


def setup_logging(log_file: str = "clipper.log"):
    """Configure logger to stream to stdout and append to clipper.log."""
    logger = logging.getLogger("clipper")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        c_handler = logging.StreamHandler(sys.stdout)
        f_handler = logging.FileHandler(log_file, encoding="utf-8")
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        c_handler.setFormatter(formatter)
        f_handler.setFormatter(formatter)
        logger.addHandler(c_handler)
        logger.addHandler(f_handler)
    return logger


logger = setup_logging()


def fmt_hms(sec: float) -> str:
    sec = int(max(0, sec))
    h, m, x = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}:{m:02d}:{x:02d}" if h else f"{m}:{x:02d}"


def detect_pipeline_moments(
    vod_input: str,
    chat_input: Optional[str] = None,
    quality: str = "1080p",
    top: Optional[int] = None,
    before: int = 20,
    after: int = 20,
    window: int = 5,
    z_thresh: float = 2.0,
    min_msgs: int = 10,
    merge_gap: int = 15,
    safety_max: int = 50,
    model: Optional[str] = None,
    cpu: bool = False,
    cache_dir: str = "downloads",
    job_id: Optional[str] = None,
    progress_callback: Optional[Callable[[str, int, str, Dict[str, Any]], None]] = None,
    campaign: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Optional[str], List[Dict[str, Any]]]:
    """Phase 1: Download audio-only & chat upfront, transcribe full stream ONCE, and detect hype moments."""
    check_cancelled_or_paused(job_id)
    setup_cuda_dlls()
    os.makedirs(cache_dir, exist_ok=True)
    cfg = load_config()

    log_job_message(job_id, f"Initiating audio-first stream ingestion for {vod_input}...")

    # 1. Download / Resolve Audio & Chat (Audio-Only upfront)
    def on_dl_progress(sub_stage: str, info: Dict[str, Any]):
        check_cancelled_or_paused(job_id)
        if not progress_callback:
            return

        pct = info.get("percent", 0.0)
        if sub_stage == "download_audio":
            overall_pct = int(min(15, (pct / 100.0) * 15))
            speed = info.get("speed", "")
            size = info.get("size", "")
            eta = info.get("eta", "")
            parts = [f"Downloading audio: {pct:.1f}%"]
            if speed:
                parts.append(f"at {speed}")
            if size:
                parts.append(f"({size})")
            if eta:
                parts.append(f"ETA {eta}")
            msg = " ".join(parts) if len(parts) > 1 else (info.get("status") or "Downloading stream audio...")
            progress_callback("download", overall_pct, msg, info)
        elif sub_stage == "download_chat":
            msg = info.get("status") or "Downloading chat replay..."
            progress_callback("download", 18, f"Chat: {msg}", info)

    if progress_callback:
        progress_callback("download", 2, "Connecting to stream source (audio-first)...", {"stage_pct": 0})

    # YouTube chat replay takes minutes to fetch, so it runs in the background while the
    # audio downloads and Whisper works, instead of blocking (or being killed after 60s).
    chat_thread = None
    chat_box: Dict[str, Any] = {}
    if is_youtube(vod_input) and not chat_input:
        import threading
        yt_vod_dir = os.path.abspath(os.path.join(cache_dir, get_vod_id(vod_input)))
        os.makedirs(yt_vod_dir, exist_ok=True)

        def _chat_worker():
            try:
                chat_box["path"] = fetch_youtube_chat(vod_input, yt_vod_dir, job_id=job_id)
            except Exception as e:
                logger.info(f"Chat replay fetch failed: {e}")

        chat_thread = threading.Thread(target=_chat_worker, daemon=True)
        chat_thread.start()

    audio_path, resolved_chat_path, vod_id = download_audio_and_chat(
        vod_input,
        chat_file=chat_input,
        output_dir=cache_dir,
        job_id=job_id,
        progress_callback=on_dl_progress,
        skip_youtube_chat=chat_thread is not None,
    )
    check_cancelled_or_paused(job_id)

    logger.info(f"Audio source ready: {audio_path}")
    logger.info(f"Chat source ready : {resolved_chat_path or 'None (using audio loudness/speech energy)'}")
    log_job_message(job_id, f"Audio ready: {audio_path}")

    # 2. Transcribe Full Stream Audio ONCE
    if progress_callback:
        progress_callback("transcribe", 15, "Loading Whisper model...", {"stage_pct": 0})

    def on_tx_progress(done: float, total: float, elapsed: float):
        check_cancelled_or_paused(job_id)
        if not progress_callback or total <= 0:
            return
        frac = max(0.0, min(1.0, done / total))
        speed = (done / elapsed) if elapsed > 1 else 0.0
        extra = f" · {speed:.0f}x realtime" if speed > 0 else ""
        progress_callback(
            "transcribe", 15 + int(frac * 15),
            f"Transcribing: {fmt_hms(done)} of {fmt_hms(total)} of audio done{extra}",
            {"stage_pct": frac * 100.0},
        )

    transcript_cache = os.path.join(cache_dir, vod_id, "transcript.json")
    effective_model = model or cfg.get("audio", {}).get("whisper_model", "large-v3")
    full_transcript_data = transcribe_full_audio(
        audio_path=audio_path,
        model_name=effective_model,
        use_cpu=cpu,
        output_json=transcript_cache,
        job_id=job_id,
        progress_callback=on_tx_progress,
    )
    check_cancelled_or_paused(job_id)

    if chat_thread is not None:
        if chat_thread.is_alive() and progress_callback:
            progress_callback("detect", 30, "Waiting for the chat replay to finish downloading...", {"stage_pct": 2})
        chat_thread.join(timeout=900)
        check_cancelled_or_paused(job_id)
        resolved_chat_path = chat_box.get("path") or resolved_chat_path
        if not resolved_chat_path:
            log_job_message(job_id, "No chat replay for this video; using audio, speech and replay data.")

    if progress_callback:
        progress_callback("detect", 31, "Measuring loudness, speech and chat across the stream...", {"stage_pct": 10})

    # 3. Load Chat comments if available
    comments = None
    if resolved_chat_path and os.path.isfile(resolved_chat_path):
        try:
            with open(resolved_chat_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                comments = data.get("comments", [])
                logger.info(f"Loaded {len(comments)} chat comments from {resolved_chat_path}")
                log_job_message(job_id, f"Loaded {len(comments)} chat comments.")
        except Exception as e:
            logger.warning(f"Could not load chat JSON ({e}).")
            comments = None

    # 4. Detect Hype Moments on audio / chat
    llm_cfg = cfg.get("llm", {}) or {}
    detect_top = top
    if top and llm_cfg.get("enabled"):
        # Give the judge more candidates than we need so it can actually choose
        detect_top = int(top) * int(llm_cfg.get("candidate_multiplier", 3))
    heatmap_file = os.path.join(cache_dir, vod_id, "heatmap.json")
    camp = campaign or {}
    moments = find_moments(
        comments=comments,
        video_path=audio_path,
        window=window,
        z_thresh=z_thresh,
        min_msgs=min_msgs,
        before=before,
        after=after,
        merge_gap=merge_gap,
        top=detect_top,
        safety_max=safety_max,
        job_id=job_id,
        full_transcript_data=full_transcript_data,
        heatmap_data=heatmap_file if os.path.isfile(heatmap_file) else None,
        vod_id=vod_id,
        # Without a campaign, allow up to 180s so a story isn't chopped (Shorts allow 3 min)
        min_clip_length=float(camp.get("min_clip_length") or cfg.get("signals", {}).get("default_min_clip_length", 30.0)),
        max_clip_length=float(camp.get("max_clip_length") or cfg.get("signals", {}).get("default_max_clip_length", 180.0)),
        progress_cb=(lambda f: progress_callback(
            "detect", 31 + int(f * 3), f"Measuring loudness across the stream: {f * 100:.0f}%",
            {"stage_pct": 10 + f * 80})) if progress_callback else None,
    )
    check_cancelled_or_paused(job_id)

    # 5. Phase 3: Optional Local LLM Judge Re-ranking (also fixes story start/end)
    for m in moments:
        m["len_limits"] = (float(camp.get("min_clip_length") or cfg.get("signals", {}).get("default_min_clip_length", 30.0)),
                           float(camp.get("max_clip_length") or cfg.get("signals", {}).get("default_max_clip_length", 180.0)))
    from .judge import rank_moments_with_llm
    moments = rank_moments_with_llm(
        moments=moments,
        top_n=top,
        full_transcript_data=full_transcript_data,
        comments=comments,
    )
    check_cancelled_or_paused(job_id)

    # Attach stream metadata and transcript preview to moments
    for m in moments:
        m["vod_input"] = vod_input
        m["vod_id"] = vod_id
        m["audio_path"] = audio_path
        m["quality"] = quality
        if not m.get("preview") and full_transcript_data:
            m["preview"] = get_transcript_text_in_window(full_transcript_data, m["start"], m["end"])[:100]

    log_job_message(job_id, f"Detection complete: found {len(moments)} hype moments.")

    if progress_callback:
        progress_callback(
            "detect",
            35,
            f"Found {len(moments)} moments.",
            {"count": len(moments), "stage_pct": 100},
        )

    return audio_path, resolved_chat_path, moments


def _notify_clip_done(cb, clip: Dict[str, Any]) -> None:
    """Tell the queue a clip is finished so it shows up in Clips right away."""
    if not cb:
        return
    try:
        cb(clip)
    except Exception as e:  # never let a bookkeeping problem kill the render loop
        logger.warning(f"Clip-done callback failed: {e}")


def _known_cams_path(output_dir: str) -> str:
    return os.path.join(output_dir, "stream_cams.json")


def _load_known_cams(output_dir: str) -> List[Dict[str, Any]]:
    try:
        with open(_known_cams_path(output_dir), "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _save_known_cams(output_dir: str, known: List[Dict[str, Any]]) -> None:
    try:
        with open(_known_cams_path(output_dir), "w", encoding="utf-8") as f:
            json.dump(known, f)
    except OSError:
        pass


def render_pipeline_moments(
    video_path: str,
    moments: List[Dict[str, Any]],
    output_dir: str = "clips",
    preset_name: str = "classic_yellow",
    model: str = "large-v3",
    cpu: bool = False,
    overlay: Optional[dict] = None,
    job_id: Optional[str] = None,
    progress_callback: Optional[Callable[[str, int, str, Dict[str, Any]], None]] = None,
    vod_input: Optional[str] = None,
    full_transcript_data: Optional[Dict[str, Any]] = None,
    campaign: Optional[Dict[str, Any]] = None,
    clip_done_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> List[Dict[str, Any]]:
    """Stage 4 & 5: Download needed video sections, slice transcript captions, and render vertical 9:16 shorts."""
    check_cancelled_or_paused(job_id)
    setup_cuda_dlls()
    os.makedirs(output_dir, exist_ok=True)
    cfg = load_config()

    preset = load_preset(preset_name)
    logger.info(f"Rendering {len(moments)} moments with caption preset '{preset.get('name', preset_name)}'...")
    log_job_message(job_id, f"Beginning render loop for {len(moments)} clips...")

    generated_clips: List[Dict[str, Any]] = []
    total = len(moments)
    if total == 0:
        return []
    # Cams found in any clip of this stream (overlays stay put for the whole stream)
    known_cams = _load_known_cams(output_dir)

    # If full transcript data wasn't passed directly, attempt to load it from the first moment's vod_id
    if full_transcript_data is None and moments:
        vod_id = moments[0].get("vod_id") or get_vod_id(vod_input or video_path)
        cand_transcript = os.path.join("downloads", vod_id, "transcript.json")
        if os.path.isfile(cand_transcript):
            try:
                with open(cand_transcript, "r", encoding="utf-8") as f:
                    full_transcript_data = json.load(f)
            except Exception:
                pass

    for i, m in enumerate(moments, 1):
        check_cancelled_or_paused(job_id)
        if isinstance(m, dict):
            start_sec = m["start"]
            end_sec = m["end"]
            score = m.get("score", 0.0)
            preview = m.get("preview", "")
            moment_quality = m.get("quality", "1080p")
            source_input = m.get("vod_input") or vod_input or video_path
        else:
            start_sec, end_sec, score = m[:3]
            preview = ""
            moment_quality = "1080p"
            source_input = vod_input or video_path

        clip_base = f"clip_{i:02d}"
        rough_path = os.path.abspath(os.path.join(output_dir, f"rough_{i:02d}.mp4"))
        ass_path = os.path.abspath(os.path.join(output_dir, f"cap_{i:02d}.ass"))
        final_path = os.path.abspath(os.path.join(output_dir, f"{clip_base}.mp4"))

        # Check if already rendered (Resumption)
        if os.path.isfile(final_path) and os.path.getsize(final_path) > 1024:
            logger.info(f"Clip {clip_base} already rendered; skipping to next clip.")
            log_job_message(job_id, f"Clip {clip_base} already completed, skipping.")
            transcript_file = os.path.join(output_dir, f"rough_{i:02d}.transcript.json")
            transcript_text = ""
            word_count = 0
            if os.path.isfile(transcript_file):
                try:
                    with open(transcript_file, "r", encoding="utf-8") as tf:
                        w_data = json.load(tf)
                        t_words = w_data.get("words", [])
                        transcript_text = " ".join(w.get("word", "") for w in t_words)
                        word_count = len(t_words)
                except Exception:
                    pass

            cached_clip = {
                "index": i,
                "filename": os.path.basename(final_path),
                "path": final_path,
                "start_seconds": start_sec,
                "end_seconds": end_sec,
                "duration": end_sec - start_sec,
                "hype_score": score,
                "preview": preview,
                "word_count": word_count,
                "transcript": transcript_text,
            }
            generated_clips.append(cached_clip)
            _notify_clip_done(clip_done_callback, cached_clip)
            continue


        def clip_step(frac: float, msg: str):
            # frac = how far through THIS clip (0..1); reported as % of the whole render step
            if progress_callback:
                stage_pct = ((i - 1) + frac) / total * 100.0
                progress_callback("render", 35 + int(stage_pct * 0.6), msg,
                                  {"clip_index": i, "total": total, "stage_pct": stage_pct})

        # Step A: Download required video section (or cut from local video)
        clip_step(0.0, f"Clip {i} of {total}: downloading the video for {start_sec:.0f}s-{end_sec:.0f}s")

        if not (os.path.isfile(rough_path) and os.path.getsize(rough_path) > 1024):
            dur = end_sec - start_sec
            if is_url(source_input):
                # Download ONLY the needed video section with padding
                sec_path, offset = download_video_section(
                    source_input,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    quality=moment_quality,
                    output_dir="downloads",
                    job_id=job_id,
                    progress_cb=lambda f: clip_step(0.3 * f, f"Clip {i} of {total}: downloading video {f * 100:.0f}%"),
                )
                # Use the full-stream audio we already have (known good, matches the captions).
                # Section downloads sometimes come back without sound.
                stream_audio = m.get("audio_path") if isinstance(m, dict) else None
                if stream_audio and os.path.isfile(stream_audio):
                    clip_step(0.35, f"Clip {i} of {total}: lining up sound")
                    fixed = os.path.splitext(sec_path)[0] + "_av.mp4"
                    sec_path, delta = attach_stream_audio(sec_path, stream_audio, start_sec - offset, fixed, job_id=job_id)
                    # If the section's picture starts `delta` s late, the moment sits `delta` s
                    # earlier inside it; shifting the cut keeps picture, sound and captions together.
                    offset = max(0.0, offset - delta)
                clip_step(0.45, f"Clip {i} of {total}: cutting")
                cut_rough_clip(sec_path, offset, offset + dur, rough_path, use_cpu=cpu, job_id=job_id)
            else:
                # Local video or extracted video
                local_media = os.path.abspath(source_input)
                # If source_input was audio-only from local file, check if original video is available
                if not local_media.endswith((".mp4", ".mkv", ".mov", ".avi", ".webm")):
                    cand_video = local_media.rsplit(".", 1)[0] + ".mp4"
                    if os.path.isfile(cand_video):
                        local_media = cand_video
                cut_rough_clip(local_media, start_sec, end_sec, rough_path, use_cpu=cpu, job_id=job_id)

        check_cancelled_or_paused(job_id)

        # Step B: Subtitles (Slice from full transcript, or fallback to per-clip)
        words: List[Tuple[float, float, str]] = []
        if full_transcript_data:
            words = slice_transcript(full_transcript_data, start_sec, end_sec)

        if not words:
            clip_step(0.5, f"Clip {i} of {total}: transcribing")
            words = transcribe_clip(
                rough_path,
                model_name=model,
                use_cpu=cpu,
                cache_dir=output_dir,
                job_id=job_id,
            )

        check_cancelled_or_paused(job_id)

        # Dead-air trimming: shrink gaps > 0.4s down to 0.15s and retime captions
        silence_cfg = cfg.get("polish", {}).get("silence", {})
        if silence_cfg.get("remove_internal_dead_air", False) and len(words) > 1:
            from .cutter import compress_internal_dead_air
            min_g = float(silence_cfg.get("dead_air_min_gap_seconds", 0.40))
            tgt_g = float(silence_cfg.get("dead_air_target_gap_seconds", 0.15))
            tight_rough = rough_path.replace(".mp4", "_tight.mp4")
            words, tight_path = compress_internal_dead_air(
                words=words,
                rough_path=rough_path,
                output_path=tight_rough,
                min_gap_sec=min_g,
                target_gap_sec=tgt_g,
                use_cpu=cpu,
                job_id=job_id,
            )
            if tight_path != rough_path and os.path.isfile(tight_path):
                rough_path = tight_path
                from .detection import get_media_duration_seconds
                dur = float(get_media_duration_seconds(rough_path) or dur)

        # Detect facecam and determine vertical layout
        clip_step(0.55, f"Clip {i} of {total}: checking for facecam / people")
        clip_layout = (m.get("layout") if isinstance(m, dict) else None) or "auto"
        facecam_info = None
        layout_note = ""
        if clip_layout in ("auto", "split", "duo", "face", "irl"):
            facecam_info = detect_facecam(rough_path, known_cams=known_cams)
            known_cams = merge_known_cams(known_cams, facecam_info.get("cams") or [])
            _save_known_cams(output_dir, known_cams)
            # The stream type picked for the whole job is a preference: each clip is checked,
            # so a part of the stream with no cam (or two cams) still gets a layout that fits.
            active_layout, layout_note = resolve_layout(clip_layout, facecam_info)
        else:
            active_layout = clip_layout

        # Hook title: from LLM judge -> fallback to first strong phrase of transcript
        hook_title = m.get("hook_title") if isinstance(m, dict) else None
        if not hook_title and words:
            hook_title = extract_hook_phrase(words)

        # Step C: Subtitles ASS adapted to layout with Hook Title
        make_ass(words, ass_path, preset=preset, layout=active_layout, hook_title=hook_title,
                 caption_y=caption_anchor_y(active_layout, facecam_info))

        # Step D: Render Vertical 9:16
        clip_step(0.65, f"Clip {i} of {total}: rendering 9:16 ({active_layout})")

        render_vertical_clip(
            rough_path,
            ass_path,
            final_path,
            overlay=overlay,
            use_cpu=cpu,
            job_id=job_id,
            layout=active_layout,
            facecam_info=facecam_info,
            progress_cb=lambda f: clip_step(0.65 + 0.3 * f, f"Clip {i} of {total}: rendering 9:16 ({active_layout}) {f * 100:.0f}%"),
        )
        check_cancelled_or_paused(job_id)

        transcript_text = " ".join(w[2] for w in words)
        dur = round(end_sec - start_sec, 2)

        # Step E: QC and Platform Metadata
        qc_report = perform_qc_check(
            final_path,
            duration=dur,
            campaign=campaign,
            facecam_info=facecam_info,
            word_count=len(words),
            layout=active_layout,
            source_height=video_height(rough_path),
        )

        platform_meta = generate_platform_metadata(
            hook_title=hook_title or "",
            transcript=transcript_text,
            campaign=campaign,
        )

        # Save metadata and platform captions txt
        meta_json_path = os.path.join(output_dir, f"{clip_base}_metadata.json")
        captions_txt_path = os.path.join(output_dir, f"{clip_base}_captions.txt")

        clip_dict = {
            "index": i,
            "filename": os.path.basename(final_path),
            "path": final_path,
            "start_seconds": start_sec,
            "end_seconds": end_sec,
            "duration": dur,
            "vod_id": (m.get("vod_id") if isinstance(m, dict) else None) or get_vod_id(source_input),
            # kept so the Studio editor can re-cut a longer range from the same source later
            "vod_input": source_input,
            "audio_path": (m.get("audio_path") if isinstance(m, dict) else None),
            "quality": moment_quality,
            "rough_path": rough_path,
            "ass_path": ass_path,
            "breakdown": m.get("breakdown") if isinstance(m, dict) else None,
            "llm_reason": m.get("llm_reason") if isinstance(m, dict) else None,
            "hype_score": score,
            "sub_scores": m.get("sub_scores") if isinstance(m, dict) else None,
            "hook_title": hook_title,
            "preview": preview,
            "word_count": len(words),
            "transcript": transcript_text,
            "layout": active_layout,
            "layout_note": layout_note,
            "facecam": facecam_info,
            "qc": qc_report,
            "platforms": platform_meta,
        }

        # Only now does the moment count as clipped (never clip it twice)
        try:
            from .signals import record_clipped_moment
            rec_vod = (m.get("vod_id") if isinstance(m, dict) else None) or get_vod_id(source_input)
            record_clipped_moment(rec_vod, float(m["start"]) if isinstance(m, dict) else start_sec,
                                  float(m["end"]) if isinstance(m, dict) else end_sec, score)
        except Exception as rec_err:
            logger.debug(f"Could not record clipped moment: {rec_err}")

        try:
            with open(meta_json_path, "w", encoding="utf-8") as f:
                json.dump(clip_dict, f, indent=2)
            with open(captions_txt_path, "w", encoding="utf-8") as f:
                f.write(
                    f"=== {hook_title or 'CLIP ' + str(i)} ===\n\n"
                    f"--- YOUTUBE SHORTS ---\n"
                    f"Title: {platform_meta['youtube_title']}\n\n"
                    f"Description:\n{platform_meta['youtube_description']}\n\n"
                    f"--- TIKTOK ---\n"
                    f"Caption:\n{platform_meta['tiktok_caption']}\n\n"
                    f"--- INSTAGRAM REELS ---\n"
                    f"Caption:\n{platform_meta['reels_caption']}\n\n"
                    f"--- X (TWITTER) ---\n"
                    f"Post:\n{platform_meta['x_tweet']}\n"
                )
        except Exception as e:
            logger.warning(f"Could not save clip metadata or captions txt: {e}")

        generated_clips.append(clip_dict)
        _notify_clip_done(clip_done_callback, clip_dict)
        log_job_message(job_id, f"Finished rendering clip {i} of {total} ({os.path.basename(final_path)})")

        clip_step(1.0, f"Finished clip {i} of {total}")

    # Early clips were checked before later ones taught us where this stream's cams sit: give
    # any clip that is missing a known cam a second look (and a re-render if it really was).
    for gi, c in enumerate(list(generated_clips)):
        try:
            check_cancelled_or_paused(job_id)
            fc = c.get("facecam")
            if not fc or len(fc.get("cams") or []) >= len(known_cams):
                continue
            mi = int(c.get("index", gi + 1)) - 1
            m = moments[mi] if 0 <= mi < len(moments) else {}
            requested = (m.get("layout") if isinstance(m, dict) else None) or "auto"
            if requested not in ("auto", "split", "duo", "face", "irl"):
                continue
            rough = c.get("rough_path")
            if not rough or not os.path.isfile(rough):
                continue
            new_info = detect_facecam(rough, known_cams=known_cams)
            if len(new_info.get("cams") or []) <= len(fc.get("cams") or []):
                continue
            log_job_message(job_id, f"Clip {c.get('index')}: found a cam the first look missed, re-rendering")
            if progress_callback:
                progress_callback("render", 95, f"Re-checking cams: re-rendering clip {c.get('index')}", {})
            upd = dict(c, facecam=new_info, layout=requested)
            new_clip = rerender_clip(upd, preset_name=preset_name, campaign=campaign, overlay=overlay, cpu=cpu)
            generated_clips[gi] = new_clip
            _notify_clip_done(clip_done_callback, new_clip)
        except Exception as e:
            if "ancel" in str(type(e).__name__) or "Pause" in str(type(e).__name__):
                raise
            logger.warning(f"Second look at clip {c.get('index')} failed: {e}")

    return generated_clips


def run_pipeline(
    vod_input: str,
    chat_input: Optional[str] = None,
    quality: str = "1080p",
    top: Optional[int] = 8,
    before: int = 20,
    after: int = 20,
    window: int = 5,
    z_thresh: float = 2.0,
    min_msgs: int = 10,
    merge_gap: int = 15,
    safety_max: int = 50,
    model: str = "large-v3",
    cpu: bool = False,
    preset_name: str = "classic_yellow",
    output_dir: str = "clips",
    cache_dir: str = "downloads",
    overlay: Optional[dict] = None,
    job_id: Optional[str] = None,
    moments: Optional[List[Dict[str, Any]]] = None,
    detect_only: bool = False,
    progress_callback: Optional[Callable[[str, int, str, Dict[str, Any]], None]] = None,
    campaign: Optional[Dict[str, Any]] = None,
) -> Any:
    """Execute the stream clipper pipeline end-to-end or staged."""
    check_cancelled_or_paused(job_id)

    # If moments already provided, jump straight to rendering
    if moments is not None:
        return render_pipeline_moments(
            video_path=vod_input,
            moments=moments,
            output_dir=output_dir,
            preset_name=preset_name,
            model=model,
            cpu=cpu,
            overlay=overlay,
            job_id=job_id,
            progress_callback=progress_callback,
            vod_input=vod_input,
            campaign=campaign,
        )

    # Detect moments (audio-first + full transcript)
    audio_path, chat_path, detected_moments = detect_pipeline_moments(
        vod_input=vod_input,
        chat_input=chat_input,
        quality=quality,
        top=top,
        before=before,
        after=after,
        window=window,
        z_thresh=z_thresh,
        min_msgs=min_msgs,
        merge_gap=merge_gap,
        safety_max=safety_max,
        model=model,
        cpu=cpu,
        cache_dir=cache_dir,
        job_id=job_id,
        progress_callback=progress_callback,
    )

    if detect_only:
        return detected_moments

    if not detected_moments:
        logger.warning("No hype moments detected.")
        return []

    return render_pipeline_moments(
        video_path=vod_input,
        moments=detected_moments,
        output_dir=output_dir,
        preset_name=preset_name,
        model=model,
        cpu=cpu,
        overlay=overlay,
        job_id=job_id,
        progress_callback=progress_callback,
        vod_input=vod_input,
        campaign=campaign,
    )


_VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".ts", ".flv")
_LIVE_NAME = __import__("re").compile(r"^live_([A-Za-z0-9_]+?)_\d{6}_\d+s")


def _is_video_file(path: Optional[str]) -> bool:
    """True only for an existing file that has a picture (job['video_path'] is often audio-only)."""
    return bool(path) and os.path.isfile(path) and os.path.getsize(path) > 1024 and video_height(path) > 0


def _live_buffer_for_clip(clip: Dict[str, Any], need_until: float,
                          why: Optional[List[str]] = None) -> Optional[str]:
    """The live recording that was being written when this clip was made.

    Never guesses: if the stream folder can't be identified uniquely, or no recording in it
    covers the clip's time, returns None. (Cutting from another stream's buffer, or from a
    newer recording after the buffer was rotated, gives the wrong footage.)
    `why`, if given, gets a plain-words reason appended when nothing is found.
    """
    def miss(reason: str) -> None:
        if why is not None:
            why.append(reason)
        return None
    import re as _re
    root = os.path.join("downloads", "live_buffer")
    dirs: List[str] = []
    if clip.get("buffer_file"):
        dirs = [os.path.dirname(os.path.abspath(clip["buffer_file"]))]
    elif clip.get("stream_id"):
        dirs = [os.path.join(root, clip["stream_id"])]
    else:
        m = _LIVE_NAME.match(os.path.basename(clip.get("filename") or clip.get("path") or ""))
        if m and os.path.isdir(root):
            short = m.group(1)
            dirs = [os.path.join(root, d) for d in os.listdir(root)
                    if os.path.isdir(os.path.join(root, d))
                    and _re.sub(r"[^a-zA-Z0-9_]", "", d)[:8] == short]
    dirs = [d for d in dirs if os.path.isdir(d)]
    if len(dirs) != 1:
        if len(dirs) > 1:
            logger.warning(f"Clip {clip.get('filename')}: {len(dirs)} live buffers match; not guessing")
            return miss("more than one stream recording could belong to this clip")
        return miss("the stream recording folder for this clip is gone")
    d = dirs[0]
    files = [os.path.join(d, f) for f in os.listdir(d)
             if f == "live_stream.ts" or (f.startswith("live_stream_prev_") and f.endswith(".ts"))]
    files = [f for f in files if os.path.getsize(f) > 1024 * 1024]
    created = clip.get("created_at")
    if created:
        # the recording active at clip time is the one that was last written at/after that time
        later = [f for f in files if os.path.getmtime(f) >= float(created) - 120]
        files = sorted(later, key=os.path.getmtime)[:1]
    else:
        files = [f for f in files if os.path.basename(f) == "live_stream.ts"]
    if not files:
        return miss("the recording this clip came from was replaced or deleted")
    from .detection import get_media_duration_seconds
    try:
        if get_media_duration_seconds(files[0]) + 0.5 < need_until:
            return miss("the stream recording is shorter than this clip's time")
    except Exception:
        return miss("the stream recording could not be read")
    return os.path.abspath(files[0])


def _recut_rough(clip: Dict[str, Any], new_start: float, new_end: float, rough: str, cpu: bool,
                 source_video: Optional[str] = None, vod_input: Optional[str] = None) -> None:
    """Make a new rough clip for [new_start, new_end] (stream time). Writes to a temp file first,
    so a failed cut never destroys the existing rough clip."""
    cur_start = float(clip.get("start_seconds", 0.0))
    cur_end = float(clip.get("end_seconds", cur_start + float(clip.get("duration", 30.0))))
    tmp = os.path.splitext(rough)[0] + ".recut.mp4"
    if os.path.isfile(tmp):
        os.remove(tmp)

    def _done():
        if not (os.path.isfile(tmp) and os.path.getsize(tmp) > 1024):
            raise RuntimeError("Re-cut produced no video")
        os.replace(tmp, rough)

    # 1. Shortening only: trim the existing rough clip (no source needed)
    if new_start >= cur_start - 0.05 and new_end <= cur_end + 0.05 and _is_video_file(rough):
        off = max(0.0, new_start - cur_start)
        cut_rough_clip(rough, off, off + (new_end - new_start), tmp, use_cpu=cpu)
        return _done()

    # 2. An explicit full video file
    for cand in (source_video, clip.get("source_video")):
        if _is_video_file(cand):
            cut_rough_clip(cand, new_start, new_end, tmp, use_cpu=cpu)
            return _done()

    # 3. Live clip: the stream's own recording
    is_live = bool(clip.get("buffer_file") or clip.get("stream_id")
                   or _LIVE_NAME.match(os.path.basename(clip.get("filename") or clip.get("path") or "")))
    if is_live:
        buf = _live_buffer_for_clip(clip, new_end)
        if not buf:
            raise RuntimeError("The live recording for this clip is gone or doesn't cover that time, "
                               "so the clip can only be shortened, not extended.")
        cut_rough_clip(buf, new_start, new_end, tmp, use_cpu=cpu)
        return _done()

    # 4. URL job: download just that section again (same path as a normal render)
    src = vod_input or clip.get("vod_input")
    if src and is_url(src):
        sec_path, offset = download_video_section(src, start_sec=new_start, end_sec=new_end,
                                                  quality=clip.get("quality", "1080p"), output_dir="downloads")
        audio = clip.get("audio_path")
        if audio and os.path.isfile(audio):
            fixed = os.path.splitext(sec_path)[0] + "_av.mp4"
            sec_path, delta = attach_stream_audio(sec_path, audio, new_start - offset, fixed)
            offset = max(0.0, offset - delta)
        cut_rough_clip(sec_path, offset, offset + (new_end - new_start), tmp, use_cpu=cpu)
        return _done()

    # 5. Local file job: the original video next to the audio
    if src and not is_url(src):
        local = os.path.abspath(src)
        if not _is_video_file(local):
            local = os.path.splitext(local)[0] + ".mp4"
        if _is_video_file(local):
            cut_rough_clip(local, new_start, new_end, tmp, use_cpu=cpu)
            return _done()

    raise RuntimeError("Can't find the original video for this clip, so it can only be shortened, not extended.")


_UNSET = object()

def rerender_clip(clip: Dict[str, Any], layout: Optional[str] = None, hook_title: Optional[str] = None,
                  hook_x: Optional[int] = None, hook_y: Optional[int] = None,
                  hook_font_size: Optional[int] = None,
                  preset_name: Optional[str] = None, campaign: Optional[Dict[str, Any]] = None,
                  overlay: Optional[dict] = None, cpu: bool = False,
                  start_seconds: Optional[float] = None, end_seconds: Optional[float] = None,
                  captions_enabled: bool = True, caption_glow: bool = True, caption_x: Optional[int] = None, caption_y: Optional[int] = None,
                  font_size: Optional[int] = None, custom_cam: Any = _UNSET,
                  custom_game: Any = _UNSET, source_video: Optional[str] = None,
                  vod_input: Optional[str] = None,
                  progress_cb: Optional[Callable[[float], None]] = None) -> Dict[str, Any]:
    """Re-render ONE finished clip with customized layout, bounding crop zones, timeline trims, and captions."""
    clip_dir = os.path.dirname(clip["path"])
    idx = int(clip.get("index", 1))
    rough = clip.get("rough_path") or os.path.join(clip_dir, f"rough_{idx:02d}.mp4")
    ass = clip.get("ass_path") or os.path.join(clip_dir, f"cap_{idx:02d}.ass")

    cur_start = float(clip.get("start_seconds", 0.0))
    cur_end = float(clip.get("end_seconds", cur_start + float(clip.get("duration", 30.0))))
    new_start = round(float(start_seconds), 2) if start_seconds is not None else cur_start
    new_end = round(float(end_seconds), 2) if end_seconds is not None else cur_end
    if new_end <= new_start:
        new_end = new_start + 15.0
    new_duration = round(new_end - new_start, 2)

    # If the time range changed, make a new rough clip for exactly that range
    time_changed = abs(new_start - cur_start) > 0.05 or abs(new_end - cur_end) > 0.05
    if time_changed:
        _recut_rough(clip, new_start, new_end, rough, cpu, source_video=source_video, vod_input=vod_input)

    if not os.path.isfile(rough):
        raise FileNotFoundError(f"Rough clip not found: {rough}")

    new_layout = (layout or clip.get("layout") or "auto").lower()
    new_hook = clip.get("hook_title") if hook_title is None else hook_title.strip()

    words: List[Tuple[float, float, str]] = []
    vod_id = clip.get("vod_id")
    tpath = os.path.join("downloads", vod_id, "transcript.json") if vod_id else None
    if tpath and os.path.isfile(tpath):
        with open(tpath, "r", encoding="utf-8") as f:
            words = slice_transcript(json.load(f), new_start, new_end)
    if not words:
        words = transcribe_clip(rough, use_cpu=cpu, cache_dir=clip_dir)

    facecam_info = dict(clip.get("facecam") or {})
    if custom_cam is not _UNSET:
        if custom_cam is not None:
            facecam_info["custom_cam"] = custom_cam
            facecam_info["found"] = True
            facecam_info["cams"] = [{"rect": list(custom_cam)}]
        else:
            facecam_info["custom_cam"] = None
            facecam_info["cams"] = []
            facecam_info["found"] = False
            if new_layout == "split":
                new_layout = "gameplay"

    if custom_game is not _UNSET:
        if custom_game is not None:
            facecam_info["custom_game"] = custom_game
        else:
            facecam_info["custom_game"] = None

    # Old clip without cam info and no box drawn by the user: detect the cam now so a cam layout
    # has something to show. (Skip when the user drew a box, or explicitly removed the cam.)
    user_removed_cam = custom_cam is None
    has_user_cam = bool(facecam_info.get("custom_cam"))
    if (new_layout in ("auto", "split", "duo", "face", "irl") and "cams" not in facecam_info
            and not has_user_cam and not user_removed_cam):
        detected = detect_facecam(rough) or {}
        if facecam_info.get("custom_game"):
            detected["custom_game"] = facecam_info["custom_game"]
        facecam_info = detected

    new_layout, layout_note = resolve_layout(new_layout, facecam_info, explicit=(layout is not None))

    ass_to_use = None
    if captions_enabled or (new_hook and new_hook.strip()):
        preset = load_preset(preset_name or clip.get("preset") or "classic_yellow")
        c_y = caption_y if caption_y is not None else caption_anchor_y(new_layout, facecam_info)
        make_ass(words if captions_enabled else [], ass, preset=preset, layout=new_layout,
                 hook_title=new_hook,  # "" = user removed the hook; don't auto-make one
                 hook_x=hook_x, hook_y=hook_y, hook_font_size=hook_font_size,
                 caption_y=c_y, caption_x=caption_x, font_size=font_size, caption_glow=caption_glow)
        ass_to_use = ass

    # Render next to the clip and swap it in only when done: the old clip stays playable while
    # rendering, and a failed render no longer leaves a broken file in its place.
    tmp_out = os.path.splitext(clip["path"])[0] + ".rendering.mp4"
    try:
        render_vertical_clip(rough, ass_to_use, tmp_out, overlay=overlay, use_cpu=cpu,
                             layout=new_layout, facecam_info=facecam_info, progress_cb=progress_cb)
        if not (os.path.isfile(tmp_out) and os.path.getsize(tmp_out) > 1024):
            raise RuntimeError("Render produced no video")
        os.replace(tmp_out, clip["path"])
        # the renderer writes its thumbnail next to the file it rendered: bring it along
        tmp_jpg = os.path.splitext(tmp_out)[0] + ".jpg"
        if os.path.isfile(tmp_jpg):
            os.replace(tmp_jpg, os.path.splitext(clip["path"])[0] + ".jpg")
    finally:
        for leftover in (tmp_out, os.path.splitext(tmp_out)[0] + ".jpg"):
            if os.path.isfile(leftover):
                try:
                    os.remove(leftover)
                except OSError:
                    pass

    clip = dict(clip)
    clip["start_seconds"] = new_start
    clip["end_seconds"] = new_end
    clip["duration"] = new_duration
    clip["layout"] = new_layout
    clip["layout_note"] = layout_note
    clip["hook_title"] = new_hook
    clip["facecam"] = facecam_info
    clip["captions_enabled"] = captions_enabled
    clip["caption_glow"] = caption_glow
    clip["rendered_at"] = time.time()
    clip["busy"] = False
    if custom_cam is not _UNSET:
        clip["custom_cam"] = custom_cam
    if custom_game is not _UNSET:
        clip["custom_game"] = custom_game
    if caption_x is not None or caption_y is not None or font_size is not None:
        clip["caption_pos"] = {"x": caption_x, "y": caption_y, "size": font_size}
    if hook_x is not None or hook_y is not None or hook_font_size is not None:
        clip["hook_pos"] = {"x": hook_x, "y": hook_y, "size": hook_font_size}
    if preset_name:
        clip["preset"] = preset_name
    clip["qc"] = perform_qc_check(clip["path"], duration=new_duration, campaign=campaign,
                                  facecam_info=facecam_info, word_count=len(words), layout=new_layout,
                                  source_height=video_height(rough))
    clip["platforms"] = generate_platform_metadata(hook_title=new_hook or "",
                                                   transcript=clip.get("transcript", ""), campaign=campaign)
    clip["rendered_at"] = time.time()

    # Save metadata JSON file alongside the clip
    meta_path = os.path.splitext(clip["path"])[0] + "_metadata.json"
    try:
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(clip, f, indent=2, default=str)
    except Exception:
        pass

    return clip
