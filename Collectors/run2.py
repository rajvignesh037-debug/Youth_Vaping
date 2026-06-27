"""
TikTok Data Collection - Run 2 (THUMBNAILS + CLIP + OCR)
Purpose : Download thumbnails, run CLIP embeddings and OCR
          All linked to posts via video_id from Run 1
Budget  : $0 Apify — uses cover_url already in run1_posts.csv
Expected: ~2,791 thumbnails processed

Requirements:
    pip install pandas python-dotenv requests Pillow torch torchvision pytesseract
    pip install git+https://github.com/openai/CLIP.git
    # Tesseract binary: https://github.com/UB-Mannheim/tesseract/wiki
"""

from dotenv import load_dotenv
import pandas as pd
import requests
import torch
import clip
import os
import time
import logging
from PIL import Image
from datetime import datetime

try:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("pytesseract not installed — OCR will be skipped")

load_dotenv()

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

RUN1_POSTS_FILE = "tiktok_data/run1/run1_posts.csv"
OUTPUT_DIR      = "tiktok_data/run2"
THUMBNAILS_DIR  = os.path.join(OUTPUT_DIR, "thumbnails")
META_FILE       = os.path.join(OUTPUT_DIR, "run2_visual_meta.csv")
LOG_FILE        = os.path.join(OUTPUT_DIR, "run2_log.txt")

TOP_N_POSTS     = 3000   # top posts by views

os.makedirs(THUMBNAILS_DIR, exist_ok=True)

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
# LOAD CLIP MODEL
# ─────────────────────────────────────────────

log.info("Loading CLIP model...")
device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
log.info(f"CLIP loaded on {device}")

VAPING_LABELS = [

    # Youth behavior
    "teenager vaping in school bathroom or classroom",
    "young person holding vape in selfie or social setting",

    # Product-focused
    "close-up of disposable vape or e-cigarette product",
    "vape product displayed like advertisement or promotion",

    # Anti-vaping
    "anti-vaping warning poster or health campaign",
    "person quitting vaping or rejecting nicotine use",

    # Lifestyle / normalization
    "influencer promoting vaping lifestyle to young audience",
    "group of teenagers socially vaping together",

    # Health / harm
    "hospital, lung damage, or vaping health consequences",
    "healthy smoke-free lifestyle or wellness content",

    # Text-heavy misinformation
    "thumbnail containing text claiming vaping is safe",
]

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def clean_video_id(raw_id):
    """
    video_id is stored as float in CSV (e.g. 7.633101e+18).
    Convert to correct integer string without scientific notation.
    """
    try:
        return str(int(float(raw_id)))
    except Exception:
        return str(raw_id)


def get_processed_videos():
    if os.path.exists(META_FILE):
        df = pd.read_csv(META_FILE)
        return set(df["video_id"].astype(str).tolist())
    return set()


def save_progress(results):
    pd.DataFrame(results).to_csv(META_FILE, index=False, encoding="utf-8")
    log.info(f"Saved {len(results)} visual records")


def download_thumbnail(video_id, thumbnail_url):
    """Download cover image. Returns local path or None on failure."""
    save_path = os.path.join(THUMBNAILS_DIR, f"{video_id}.jpg")
    if os.path.exists(save_path):
        return save_path
    try:
        response = requests.get(thumbnail_url, timeout=15)
        if response.status_code == 200:
            with open(save_path, "wb") as f:
                f.write(response.content)
            return save_path
        else:
            log.warning(f"Thumbnail {video_id}: HTTP {response.status_code}")
    except Exception as e:
        log.error(f"Thumbnail download error for {video_id}: {e}")
    return None


def run_clip(image_path):
    """Run CLIP zero-shot classification. Returns (embedding, top_label, confidence)."""
    try:
        image       = clip_preprocess(Image.open(image_path)).unsqueeze(0).to(device)
        text_tokens = clip.tokenize(VAPING_LABELS).to(device)
        with torch.no_grad():
            img_feat  = clip_model.encode_image(image)
            txt_feat  = clip_model.encode_text(text_tokens)
            img_feat /= img_feat.norm(dim=-1, keepdim=True)
            txt_feat /= txt_feat.norm(dim=-1, keepdim=True)
            similarity      = (100.0 * img_feat @ txt_feat.T).softmax(dim=-1)
            values, indices = similarity[0].topk(1)
        return (
            img_feat[0].cpu().numpy().tolist(),
            VAPING_LABELS[indices[0].item()],
            round(values[0].item(), 4),
        )
    except Exception as e:
        log.error(f"CLIP error for {image_path}: {e}")
        return None, None, None


def run_ocr(image_path):
    """Extract text from thumbnail using Tesseract."""
    if not OCR_AVAILABLE:
        return None
    try:
        text = pytesseract.image_to_string(Image.open(image_path)).strip()
        return text if text else None
    except Exception as e:
        log.error(f"OCR error for {image_path}: {e}")
        return None


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    log.info("TikTok Run 2 - Thumbnails + CLIP + OCR Started")

    if not os.path.exists(RUN1_POSTS_FILE):
        log.error("run1_posts.csv not found. Complete Run 1 first!")
        return

    # Load posts — fix float video_id immediately on load
    posts_df = pd.read_csv(RUN1_POSTS_FILE, dtype={"video_id": str})
    posts_df["video_id"] = posts_df["video_id"].apply(clean_video_id)

    # Sort by views, take top N, drop rows with no cover_url
    posts_df = (
        posts_df
        .sort_values("views", ascending=False)
        .head(TOP_N_POSTS)
        .dropna(subset=["cover_url"])
        .reset_index(drop=True)
    )

    # Resume support
    already_done = get_processed_videos()
    remaining    = posts_df[~posts_df["video_id"].isin(already_done)].reset_index(drop=True)

    log.info(f"Total posts with cover_url : {len(posts_df)}")
    log.info(f"Already processed          : {len(already_done)}")
    log.info(f"Remaining                  : {len(remaining)}")

    # Load existing results for resume
    results = []
    if os.path.exists(META_FILE):
        results = pd.read_csv(META_FILE).to_dict("records")

    for i, row in remaining.iterrows():
        video_id      = row["video_id"]
        thumbnail_url = row["cover_url"]

        result = {
            "video_id":        video_id,
            "url":             row.get("url"),
            "source_hashtag":  row.get("source_hashtag"),
            "thumbnail_path":  None,
            "clip_embedding":  None,
            "clip_top_label":  None,
            "clip_confidence": None,
            "ocr_text":        None,
            "processed_at":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        thumb_path = download_thumbnail(video_id, thumbnail_url)
        if thumb_path:
            result["thumbnail_path"]  = thumb_path
            emb, label, conf          = run_clip(thumb_path)
            result["clip_embedding"]  = str(emb)
            result["clip_top_label"]  = label
            result["clip_confidence"] = conf
            result["ocr_text"]        = run_ocr(thumb_path)
            log.info(f"[{i+1}/{len(remaining)}] {video_id}: {label} ({conf})")
        else:
            log.warning(f"[{i+1}/{len(remaining)}] {video_id}: thumbnail download failed")

        results.append(result)

        # Save every 50 posts
        if (i + 1) % 50 == 0:
            save_progress(results)

        # Polite delay — avoid hammering TikTok CDN
        time.sleep(0.3)

    # Final save
    save_progress(results)

    final_df = pd.DataFrame(results)
    print("\n" + "=" * 55)
    print("RUN 2 SUMMARY — THUMBNAILS + CLIP + OCR")
    print("=" * 55)
    print(f"Total processed       : {len(final_df)}")
    print(f"Thumbnails downloaded : {final_df['thumbnail_path'].notna().sum()}")
    print(f"CLIP labels applied   : {final_df['clip_top_label'].notna().sum()}")
    print(f"OCR texts extracted   : {final_df['ocr_text'].notna().sum()}")
    if "clip_top_label" in final_df.columns:
        print("\nTop visual categories:")
        print(final_df["clip_top_label"].value_counts().to_string())
    print(f"\nVisual meta saved : {META_FILE}")
    print("=" * 55)
    print("\nNext step: Run 3 (audio + Whisper)")
    log.info("Run 2 complete!")


if __name__ == "__main__":
    main()