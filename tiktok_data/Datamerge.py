"""
Master Merge — Combine all runs into one unified dataset
Produces:
    master_posts.csv    — one row per post, all modalities merged
    master_comments.csv — one row per comment, linked by video_id

Input files:
    tiktok_data/run1/run1_posts.csv
    tiktok_data/run1/run1_comments.csv
    tiktok_data/run2/run2_visual_meta.csv
    tiktok_data/run3/run3_transcriptions.csv
"""

import pandas as pd
import os
from datetime import datetime

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

RUN1_POSTS_FILE    = "tiktok_data/run1/run1_posts.csv"
RUN1_COMMENTS_FILE = "tiktok_data/run1/run1_comments.csv"
RUN2_META_FILE     = "tiktok_data/run2/run2_visual_meta.csv"
RUN3_FILE          = "tiktok_data/run3/run3_transcriptions.csv"

OUTPUT_DIR         = "tiktok_data/master"
MASTER_POSTS_FILE  = os.path.join(OUTPUT_DIR, "master_posts.csv")
MASTER_COMMENTS_FILE = os.path.join(OUTPUT_DIR, "master_comments.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def clean_video_id(df, col="video_id"):
    """Fix float video_id (e.g. 7.633e+18 -> correct integer string)."""
    df[col] = df[col].apply(lambda x: str(int(float(x))) if pd.notna(x) else None)
    return df


def load(path, label):
    if not os.path.exists(path):
        print(f"WARNING: {label} not found at {path} — skipping")
        return pd.DataFrame()
    df = pd.read_csv(path, dtype={"video_id": str})
    df = clean_video_id(df)
    print(f"Loaded {label:30s}: {len(df):,} rows, {len(df.columns)} cols")
    return df


# ─────────────────────────────────────────────
# LOAD ALL FILES
# ─────────────────────────────────────────────

print("=" * 55)
print("MASTER MERGE — Loading files")
print("=" * 55)

posts_df    = load(RUN1_POSTS_FILE,    "run1_posts.csv")
comments_df = load(RUN1_COMMENTS_FILE, "run1_comments.csv")
visual_df   = load(RUN2_META_FILE,     "run2_visual_meta.csv")
audio_df    = load(RUN3_FILE,          "run3_transcriptions.csv")

# ─────────────────────────────────────────────
# CLEAN POSTS — drop placeholder columns
# (they were None in run1 — filled by later runs)
# ─────────────────────────────────────────────

placeholder_cols = [
    "thumbnail_path", "frames_dir", "audio_path",
    "whisper_text", "ocr_text", "clip_embedding",
    "clip_top_label", "nlp_sentiment", "nlp_topic",
    "misinformation_flag"
]
posts_df = posts_df.drop(
    columns=[c for c in placeholder_cols if c in posts_df.columns]
)

# ─────────────────────────────────────────────
# PREPARE RUN 2 — keep only useful columns
# ─────────────────────────────────────────────

visual_cols = [
    "video_id",
    "thumbnail_path",
    "clip_top_label",
    "clip_confidence",
    "ocr_text",
]
visual_df = visual_df[[c for c in visual_cols if c in visual_df.columns]]

# Drop duplicate video_ids in visual (keep first)
visual_df = visual_df.drop_duplicates(subset=["video_id"])

# ─────────────────────────────────────────────
# PREPARE RUN 3 — keep only useful columns
# ─────────────────────────────────────────────

audio_cols = [
    "video_id",
    "whisper_text",
    "language",
    "status",
]
audio_df = audio_df[[c for c in audio_cols if c in audio_df.columns]]

# Drop duplicate video_ids in audio (keep first)
audio_df = audio_df.drop_duplicates(subset=["video_id"])

# ─────────────────────────────────────────────
# MERGE POSTS
# ─────────────────────────────────────────────

print("\nMerging...")

master = posts_df.copy()

# Merge Run 2 visual data
master = master.merge(visual_df, on="video_id", how="left")
print(f"After Run 2 merge : {len(master):,} rows")

# Merge Run 3 audio data
master = master.merge(audio_df, on="video_id", how="left")
print(f"After Run 3 merge : {len(master):,} rows")

# ─────────────────────────────────────────────
# ADD COMPUTED COLUMNS
# ─────────────────────────────────────────────

# Engagement rate
master["engagement_rate"] = (
    (master["likes"] + master["comments_count"] + master["shares"])
    / master["views"].replace(0, float("nan"))
).round(4)

# Multimodal coverage flags
master["has_caption"]    = master["caption"].notna()
master["has_thumbnail"]  = master["thumbnail_path"].notna()
master["has_clip"]       = master["clip_top_label"].notna()
master["has_ocr"]        = master["ocr_text"].notna()
master["has_audio"]      = master["whisper_text"].notna()

# Multimodal score (0-5) — how many modalities covered
master["multimodal_score"] = (
    master["has_caption"].astype(int) +
    master["has_thumbnail"].astype(int) +
    master["has_clip"].astype(int) +
    master["has_ocr"].astype(int) +
    master["has_audio"].astype(int)
)

# Placeholders for analysis (filled later)
master["nlp_sentiment"]      = None
master["nlp_topic"]          = None
master["misinformation_flag"] = None
master["is_bot"]             = None

# Merge timestamp
master["merged_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# ─────────────────────────────────────────────
# SAVE MASTER POSTS
# ─────────────────────────────────────────────

master.to_csv(MASTER_POSTS_FILE, index=False, encoding="utf-8")
print(f"\nMaster posts saved : {MASTER_POSTS_FILE}")

# ─────────────────────────────────────────────
# PREPARE MASTER COMMENTS
# ─────────────────────────────────────────────

# Enrich comments with post metadata for convenience
post_meta = master[[
    "video_id", "source_hashtag", "clip_top_label",
    "has_audio", "multimodal_score"
]].copy()

master_comments = comments_df.merge(post_meta, on="video_id", how="left")
master_comments["merged_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

master_comments.to_csv(MASTER_COMMENTS_FILE, index=False, encoding="utf-8")
print(f"Master comments saved : {MASTER_COMMENTS_FILE}")

# ─────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────

print("\n" + "=" * 55)
print("MASTER MERGE SUMMARY")
print("=" * 55)
print(f"Total posts          : {len(master):,}")
print(f"Total comments       : {len(master_comments):,}")
print(f"Total columns        : {len(master.columns)}")
print(f"\nMultimodal coverage:")
print(f"  Has caption        : {master['has_caption'].sum():,}")
print(f"  Has thumbnail      : {master['has_thumbnail'].sum():,}")
print(f"  Has CLIP label     : {master['has_clip'].sum():,}")
print(f"  Has OCR text       : {master['has_ocr'].sum():,}")
print(f"  Has audio/whisper  : {master['has_audio'].sum():,}")
print(f"\nMultimodal score distribution:")
print(master["multimodal_score"].value_counts().sort_index().to_string())
print(f"\nCLIP label distribution:")
print(master["clip_top_label"].value_counts().to_string())
print(f"\nColumns in master_posts.csv:")
for col in master.columns:
    print(f"  - {col}")