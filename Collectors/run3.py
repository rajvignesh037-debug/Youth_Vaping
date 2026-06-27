"""
TikTok Data Collection - Run 3 (AUDIO + TRANSCRIPTION)
Strategy:
  1. TikTok ASR subtitles — fast, free, no Whisper needed
  2. musicOriginal=True + Whisper — creator's own voice audio
  3. Skip — background music track, not useful for analysis

Requirements:
    pip install pandas python-dotenv openai-whisper apify-client requests
"""

from dotenv import load_dotenv
from token_manager import TokenManager
import pandas as pd
import requests
import whisper
import os
import re
import time
import logging
from datetime import datetime

load_dotenv()

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

RUN1_POSTS_FILE  = "tiktok_data/run1/run1_posts.csv"
RUN2_META_FILE   = "tiktok_data/run2/run2_visual_meta.csv"

OUTPUT_DIR       = "tiktok_data/run3"
AUDIO_TEMP_DIR   = os.path.join(OUTPUT_DIR, "audio_temp")

TRANSCRIPT_FILE  = os.path.join(OUTPUT_DIR, "run3_transcriptions.csv")
LOG_FILE         = os.path.join(OUTPUT_DIR, "run3_log.txt")

WHISPER_MODEL    = "small"
BATCH_SIZE       = 50
APIFY_ACTOR      = "clockworks/tiktok-scraper"

os.makedirs(AUDIO_TEMP_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# LOAD WHISPER
# ─────────────────────────────────────────────

log.info(f"Loading Whisper '{WHISPER_MODEL}' model...")
whisper_model = whisper.load_model(WHISPER_MODEL)
log.info("Whisper loaded!")

# ─────────────────────────────────────────────
# TOKEN MANAGER
# ─────────────────────────────────────────────

tm = TokenManager()

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def clean_video_id(raw_id):
    try:
        return str(int(float(raw_id)))
    except Exception:
        return str(raw_id)


def get_processed_videos():
    if os.path.exists(TRANSCRIPT_FILE):
        df = pd.read_csv(TRANSCRIPT_FILE)
        return set(df["video_id"].astype(str).tolist())
    return set()


def save_progress(results):
    pd.DataFrame(results).to_csv(
        TRANSCRIPT_FILE, index=False, encoding="utf-8"
    )
    log.info(f"Saved {len(results)} transcription records")


def build_target_list(posts_df, visual_df):
    posts_df["video_id"]  = posts_df["video_id"].apply(clean_video_id)
    visual_df["video_id"] = visual_df["video_id"].apply(clean_video_id)

    ocr_video_ids = set(
        visual_df[visual_df["ocr_text"].notna()]["video_id"].tolist()
    )
    log.info(f"Videos with OCR text : {len(ocr_video_ids)}")

    target = posts_df[
        posts_df["video_id"].isin(ocr_video_ids)
    ].copy().dropna(subset=["url"]).reset_index(drop=True)

    log.info(f"Matched with URL     : {len(target)}")
    log.info(f"No URL (skipped)     : {len(ocr_video_ids) - len(target)}")
    return target


# ─────────────────────────────────────────────
# APIFY — FETCH BATCH
# ─────────────────────────────────────────────

def fetch_apify_batch(urls_batch):
    """
    Fetch batch of TikTok posts from Apify.
    Returns dict of {video_id: item} with full response.
    """
    try:
        log.info(f"Calling Apify for {len(urls_batch)} URLs...")

        items = tm.run_with_rotation(
            actor_id  = APIFY_ACTOR,
            run_input = {
                "postURLs":             urls_batch,
                "resultsPerPage":       len(urls_batch),
                "shouldDownloadVideos": False,
                "shouldDownloadCovers": False,
                "shouldScrapeComments": False,
                "maxRequestRetries":    3,
            }
        )

        result_map = {}
        for item in items:
            video_id = clean_video_id(item.get("id", ""))
            if video_id:
                result_map[video_id] = item

        log.info(f"Apify returned {len(result_map)}/{len(urls_batch)} items")
        return result_map

    except Exception as e:
        log.error(f"Apify batch fetch error: {e}")
        return {}


# ─────────────────────────────────────────────
# STRATEGY 1: TIKTOK ASR SUBTITLES
# ─────────────────────────────────────────────

def parse_vtt(vtt_text):
    """
    Extract plain text from WebVTT subtitle format.
    VTT looks like:
        WEBVTT
        00:00:01.000 --> 00:00:03.000
        Hello this is the spoken text
    """
    lines = vtt_text.strip().split("\n")
    text_lines = []

    for line in lines:
        line = line.strip()
        # Skip header, timestamps, blank lines, cue numbers
        if (not line
                or line == "WEBVTT"
                or "-->" in line
                or line.isdigit()):
            continue
        # Remove HTML tags like <c> </c> <00:00:01.000>
        clean = re.sub(r"<[^>]+>", "", line).strip()
        if clean:
            text_lines.append(clean)

    # Deduplicate consecutive repeated lines
    # VTT often repeats lines as captions roll
    deduped = []
    for line in text_lines:
        if not deduped or line != deduped[-1]:
            deduped.append(line)

    return " ".join(deduped).strip()


def get_subtitle_transcript(item):
    """
    Try TikTok's built-in ASR subtitleLinks.
    Returns (text, "asr") or (None, None).
    """
    try:
        subtitle_links = (
            item.get("videoMeta", {}).get("subtitleLinks", []) or []
        )

        if not subtitle_links:
            log.info("No subtitle links found")
            return None, None

        # Prefer English subtitles
        eng_links = [
            s for s in subtitle_links
            if "eng" in s.get("language", "").lower()
        ]
        links_to_try = eng_links if eng_links else subtitle_links

        for sub in links_to_try:
            url = sub.get("downloadLink") or sub.get("tiktokLink")
            if not url:
                continue
            try:
                resp = requests.get(url, timeout=15)
                if resp.status_code == 200:
                    text = parse_vtt(resp.text)
                    if text:
                        log.info(
                            f"ASR subtitle language: "
                            f"{sub.get('language', 'unknown')}"
                        )
                        return text, "asr"
            except Exception as e:
                log.warning(f"Subtitle fetch error: {e}")
                continue

    except Exception as e:
        log.warning(f"Subtitle parsing error: {e}")

    return None, None


# ─────────────────────────────────────────────
# STRATEGY 2: ORIGINAL AUDIO + WHISPER
# ─────────────────────────────────────────────

def is_original_audio(item):
    """
    Check if the audio is the creator's own voice recording.
    musicOriginal=True means no background music track —
    the audio IS the creator speaking.
    musicOriginal=False means a licensed song is the audio source —
    Whisper would transcribe song lyrics, not speech.
    """
    return item.get("musicMeta", {}).get("musicOriginal", False)


def get_audio_url(item):
    """Extract direct audio URL from Apify response."""
    return item.get("musicMeta", {}).get("playUrl")


def download_audio(video_id, audio_url):
    """Download audio file with requests. Returns local path or None."""

    audio_path = os.path.join(AUDIO_TEMP_DIR, f"{video_id}.mp3")

    if os.path.exists(audio_path):
        return audio_path

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36"
        ),
        "Referer": "https://www.tiktok.com/",
    }

    try:
        resp = requests.get(
            audio_url,
            headers=headers,
            timeout=60,
            stream=True
        )
        if resp.status_code == 200:
            with open(audio_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            log.info(f"Audio downloaded: {video_id}")
            return audio_path
        else:
            log.warning(
                f"Audio download failed [{video_id}]: "
                f"HTTP {resp.status_code}"
            )
    except Exception as e:
        log.error(f"Audio download error [{video_id}]: {e}")

    return None


def transcribe_with_whisper(audio_path, video_id):
    """Transcribe audio using Whisper. Returns (text, language)."""
    try:
        result   = whisper_model.transcribe(audio_path, language=None)
        text     = result.get("text", "").strip()
        language = result.get("language")
        log.info(f"Whisper transcribed: {video_id}")
        return text or None, language
    except Exception as e:
        log.error(f"Whisper error [{video_id}]: {e}")
        return None, None
    finally:
        # Always delete audio after transcription
        if os.path.exists(audio_path):
            try:
                os.remove(audio_path)
            except Exception:
                pass


# ─────────────────────────────────────────────
# MAIN TRANSCRIPTION LOGIC
# ─────────────────────────────────────────────

def get_transcript(video_id, item):
    """
    Try transcription strategies in order:

    Strategy 1 — TikTok ASR subtitles
        Fast and accurate. TikTok runs their own speech
        recognition. We just download the .vtt text file.

    Strategy 2 — musicOriginal audio + Whisper
        Only if musicOriginal=True (creator's own voice).
        If musicOriginal=False, the audio is a background
        music track — Whisper would transcribe song lyrics,
        not speech, which pollutes the dataset.

    Strategy 3 — Skip
        No ASR and no original audio. Mark as skipped.

    Returns (text, language, method)
    """

    # ── Strategy 1: TikTok ASR ──
    text, method = get_subtitle_transcript(item)
    if text:
        language = item.get("textLanguage", "en")
        return text, language, "asr"

    # ── Strategy 2: Original audio + Whisper ──
    if is_original_audio(item):
        log.info(
            f"No ASR for {video_id} — "
            f"musicOriginal=True, trying Whisper..."
        )
        audio_url = get_audio_url(item)
        if audio_url:
            audio_path = download_audio(video_id, audio_url)
            if audio_path:
                text, language = transcribe_with_whisper(
                    audio_path, video_id
                )
                if text:
                    return text, language, "whisper"
        return None, None, "whisper_failed"

    # ── Strategy 3: Skip (background music) ──
    log.info(
        f"Skipping {video_id} — "
        f"musicOriginal=False (background music track)"
    )
    return None, None, "skipped_music_track"


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    log.info("TikTok Run 3 - Audio + Transcription Started")
    log.info(
        "Strategy: TikTok ASR → "
        "Whisper (original audio) → "
        "Skip (music track)"
    )

    if not os.path.exists(RUN1_POSTS_FILE):
        log.error("run1_posts.csv not found")
        return

    if not os.path.exists(RUN2_META_FILE):
        log.error("run2_visual_meta.csv not found")
        return

    posts_df  = pd.read_csv(RUN1_POSTS_FILE,  dtype={"video_id": str})
    visual_df = pd.read_csv(RUN2_META_FILE,    dtype={"video_id": str})

    target       = build_target_list(posts_df, visual_df)
    already_done = get_processed_videos()

    remaining = target[
        ~target["video_id"].isin(already_done)
    ].reset_index(drop=True)

    log.info(f"Already done : {len(already_done)}")
    log.info(f"Remaining    : {len(remaining)}")

    # Load existing results for resume
    results = []
    if os.path.exists(TRANSCRIPT_FILE):
        results = pd.read_csv(TRANSCRIPT_FILE).to_dict("records")

    success_count       = 0
    fail_count          = 0
    asr_count           = 0
    whisper_count       = 0
    skipped_music_count = 0
    total               = len(remaining)

    # ─────────────────────────────────────────
    # PROCESS IN BATCHES
    # ─────────────────────────────────────────

    for batch_start in range(0, total, BATCH_SIZE):

        batch     = remaining.iloc[batch_start : batch_start + BATCH_SIZE]
        batch_end = min(batch_start + BATCH_SIZE, total)

        log.info(
            f"Batch [{batch_start+1}-{batch_end}/{total}] — "
            f"calling Apify..."
        )

        urls_batch = batch["url"].tolist()
        apify_map  = fetch_apify_batch(urls_batch)

        for _, row in batch.iterrows():

            video_id = str(row["video_id"])
            page_url = row.get("url")

            log.info(f"Processing: {video_id}")

            result = {
                "video_id":       video_id,
                "url":            page_url,
                "source_hashtag": row.get("source_hashtag"),
                "whisper_text":   None,
                "language":       None,
                "method":         None,
                "status":         "pending",
                "processed_at":   datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
            }

            item = apify_map.get(video_id)

            if not item:
                log.warning(f"No Apify data for {video_id}")
                result["status"] = "no_apify_data"
                fail_count += 1
                results.append(result)
                continue

            text, language, method = get_transcript(video_id, item)

            result["whisper_text"] = text
            result["language"]     = language
            result["method"]       = method

            if text:
                result["status"] = "success"
                success_count += 1
                if method == "asr":
                    asr_count += 1
                elif method == "whisper":
                    whisper_count += 1
                preview = str(text)[:80]
                log.info(f"✓ [{method}] {video_id}: {preview}...")

            elif method == "skipped_music_track":
                result["status"] = "skipped_music_track"
                skipped_music_count += 1

            else:
                result["status"] = "transcription_failed"
                fail_count += 1

            results.append(result)

        # Save after every batch
        save_progress(results)

        log.info(
            f"Batch done — "
            f"{success_count} success "
            f"({asr_count} ASR, {whisper_count} Whisper), "
            f"{skipped_music_count} skipped (music), "
            f"{fail_count} failed"
        )

        if batch_end < total:
            log.info("Waiting 10s before next batch...")
            time.sleep(10)

    # ─────────────────────────────────────────
    # SUMMARY
    # ─────────────────────────────────────────

    final_df = pd.DataFrame(results)
    success  = final_df["whisper_text"].notna().sum()

    print("\n" + "=" * 55)
    print("RUN 3 SUMMARY — TRANSCRIPTION")
    print("=" * 55)
    print(f"Total processed      : {len(final_df)}")
    print(f"Successful           : {success}")
    print(f"  via TikTok ASR     : {asr_count}")
    print(f"  via Whisper        : {whisper_count}")
    print(f"Skipped (music)      : {skipped_music_count}")
    print(f"Failed               : {fail_count}")
    print(
        f"Success Rate         : "
        f"{success/len(final_df)*100:.1f}%"
    )

    print("\nStatus breakdown:")
    print(final_df["status"].value_counts().to_string())

    if "method" in final_df.columns:
        print("\nMethod breakdown:")
        print(final_df["method"].value_counts().to_string())

    if "language" in final_df.columns:
        print("\nLanguages detected:")
        print(
            final_df["language"]
            .value_counts()
            .to_string()
        )

    print(f"\nSaved : {TRANSCRIPT_FILE}")
    print("=" * 55)

    tm.status()
    log.info("Run 3 complete!")


if __name__ == "__main__":
    main()