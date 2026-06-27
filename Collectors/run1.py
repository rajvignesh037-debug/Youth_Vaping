"""
Clear old Run 1 data and re-run with full fields
Run this tonight for complete dataset
"""

from dotenv import load_dotenv
from token_manager import TokenManager
import pandas as pd
import os
import time
import random
import logging
from datetime import datetime

load_dotenv()
tm = TokenManager()

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

OUTPUT_DIR            = "tiktok_data/run1"
OUTPUT_FILE           = os.path.join(OUTPUT_DIR, "run1_posts.csv")
COMMENTS_FILE         = os.path.join(OUTPUT_DIR, "run1_comments.csv")
PROGRESS_FILE         = os.path.join(OUTPUT_DIR, "run1_progress.txt")
LOG_FILE              = os.path.join(OUTPUT_DIR, "run1_log.txt")

MAX_POSTS_PER_HASHTAG = 80
MAX_COMMENTS_PER_POST = 10

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# CLEAR OLD INCOMPLETE DATA
# ─────────────────────────────────────────────

for f in [OUTPUT_FILE, COMMENTS_FILE, PROGRESS_FILE]:
    if os.path.exists(f):
        os.remove(f)
        print(f"Cleared: {f}")

print("Old data cleared! Starting fresh re-run...\n")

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
# HASHTAGS
# ─────────────────────────────────────────────

HASHTAGS = [
    # Youth / Teen Specific
    "teenvaping", "youthvaping", "highschoolvaping",
    "schoolvaping", "underagevaping", "juulteens",
    "teenaddiction", "kidsandvaping",

    # Broader Vaping
    "vaping", "vape", "ecig", "ecigarette", "ecigarettes",
    "vapenation", "vapecommunity", "vapetok",
    "vapersoftiktok", "vapelife", "vapedaily",
    "vapeworld", "vapegang", "vapefam",
    "vapeculture", "vapemod", "vapetricks",
    "cloudchasing",

    # Product Specific
    "juul", "juulpod", "disposablevape",
    "elfbar", "elfbarvape", "geekbar",
    "hydevape", "lostmary", "nicotine",
    "nicotineaddiction", "nicotinesalt",
    "saltnic", "podvape",

    # Anti-vaping / Cessation
    "antivaping", "vapingkills", "novaping",
    "quitvaping", "stopvaping", "vapingawareness",
    "vapingdangers", "vapingharms", "quitsmoking",
    "smokefree", "tobaccofree", "lunghealth",

    # Youth Health
    "teenhealth", "youthhealth", "drugawareness",
    "substanceabuse", "addictionrecovery",

    # Misinformation / Perception
    "vapingfacts", "vapingmyths", "isvapingsafe",
    "vapingsideeffects", "vapingresearch",
]

HASHTAGS = list(dict.fromkeys(HASHTAGS))
log.info(f"Total unique hashtags: {len(HASHTAGS)}")

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def get_scraped_hashtags():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r") as f:
            return set(f.read().splitlines())
    return set()


def mark_hashtag_done(hashtag):
    with open(PROGRESS_FILE, "a") as f:
        f.write(hashtag + "\n")


def deduplicate_posts(df):
    if "video_id" in df.columns:
        return df.drop_duplicates(subset=["video_id"])
    return df


def deduplicate_comments(df):
    if df.empty:
        return df
    if "comment_id" in df.columns and df["comment_id"].notna().sum() > 0:
        return df.drop_duplicates(subset=["comment_id"])
    df["_dedup_key"] = (
        df["video_id"].astype(str) + "_" +
        df["comment_text"].astype(str) + "_" +
        df["author"].astype(str)
    )
    df = df.drop_duplicates(subset=["_dedup_key"])
    return df.drop(columns=["_dedup_key"])


def save_progress(posts_df, comments_df):
    posts_df.to_csv(OUTPUT_FILE,      index=False, encoding="utf-8")
    comments_df.to_csv(COMMENTS_FILE, index=False, encoding="utf-8")
    log.info(f"Saved {len(posts_df)} posts, {len(comments_df)} comments")


# ─────────────────────────────────────────────
# SCRAPER
# ─────────────────────────────────────────────

def scrape_hashtag(hashtag):
    try:
        log.info(f"Scraping #{hashtag} ...")

        items = tm.run_with_rotation(
            actor_id  = "clockworks/tiktok-scraper",
            run_input = {
                "hashtags":             [hashtag],
                "resultsPerPage":       MAX_POSTS_PER_HASHTAG,
                "shouldScrapeComments": True,
                "commentsPerPost":      MAX_COMMENTS_PER_POST,
                "shouldDownloadVideos": False,
                "shouldDownloadCovers": False,
                "maxRequestRetries":    5,
            }
        )

        if not items:
            log.warning(f"No data for #{hashtag}")
            return pd.DataFrame(), pd.DataFrame()

        posts, comments_all = [], []

        for item in items:
            video_id = item.get("id")

            posts.append({
                # Primary Key — links ALL runs together
                "video_id":           video_id,
                "url":                item.get("webVideoUrl"),
                "created_at":         item.get("createTimeISO"),

                # cover_url — needed for Run 2 thumbnails
                "cover_url":          (item.get("videoMeta", {}).get("coverUrl") or
                                       item.get("videoMeta", {}).get("originCoverUrl")),

                # Text Content
                "caption":            item.get("text"),
                "hashtags":           str(item.get("hashtags", [])),
                "mentions":           str(item.get("mentions", [])),

                # Engagement Metrics
                "views":              item.get("playCount",    0),
                "likes":              item.get("diggCount",    0),
                "shares":             item.get("shareCount",   0),
                "comments_count":     item.get("commentCount", 0),
                "saves":              item.get("collectCount", 0),

                # Video Info
                "duration_sec":       item.get("videoMeta", {}).get("duration"),
                "video_width":        item.get("videoMeta", {}).get("width"),
                "video_height":       item.get("videoMeta", {}).get("height"),

                # Author Info
                "author_id":          item.get("authorMeta", {}).get("id"),
                "author_name":        item.get("authorMeta", {}).get("name"),
                "author_nickname":    item.get("authorMeta", {}).get("nickName"),
                "author_followers":   item.get("authorMeta", {}).get("fans"),
                "author_total_likes": item.get("authorMeta", {}).get("heart"),
                "author_verified":    item.get("authorMeta", {}).get("verified"),

                # Music Metadata
                "music_id":           item.get("musicMeta", {}).get("musicId"),
                "music_name":         item.get("musicMeta", {}).get("musicName"),
                "music_author":       item.get("musicMeta", {}).get("musicAuthor"),

                # Source Tracking
                "source_hashtag":     hashtag,
                "scraped_at":         datetime.now().strftime("%Y-%m-%d %H:%M:%S"),

                # Multimodal Placeholders (filled in later runs)
                "thumbnail_path":     None,   # Run 2
                "frames_dir":         None,   # Run 4
                "audio_path":         None,   # Run 3
                "whisper_text":       None,   # Run 3
                "ocr_text":           None,   # Run 2 + 4
                "clip_embedding":     None,   # Run 2
                "clip_top_label":     None,   # Run 2
                "nlp_sentiment":      None,   # Analysis
                "nlp_topic":          None,   # Analysis
                "misinformation_flag": None,  # Analysis
            })

            # Comments linked by video_id
            raw_comments = tm.fetch_comments_for_post(item, MAX_COMMENTS_PER_POST)
            for comment in raw_comments:
                comments_all.append({
                    "video_id":       video_id,
                    "comment_id":     comment.get("id"),
                    "comment_text":   comment.get("text"),
                    "likes":          comment.get("diggCount", 0),
                    "author":         comment.get("uniqueId"),
                    "created_at":     comment.get("createTimeISO"),
                    "source_hashtag": hashtag,
                    "scraped_at":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })

        posts_df    = pd.DataFrame(posts)
        comments_df = pd.DataFrame(comments_all)
        log.info(f"Collected {len(posts_df)} posts, {len(comments_df)} comments from #{hashtag}")
        return posts_df, comments_df

    except Exception as e:
        log.error(f"Error scraping #{hashtag}: {e}")
        return pd.DataFrame(), pd.DataFrame()


def print_summary(posts_df, comments_df):
    print("\n" + "=" * 55)
    print("RUN 1 COMPLETE — FULL DATASET SUMMARY")
    print("=" * 55)
    print(f"Total posts      : {len(posts_df)}")
    print(f"Total comments   : {len(comments_df)}")
    print(f"Columns saved    : {len(posts_df.columns)}")
    print(f"Hashtags scraped : {posts_df['source_hashtag'].nunique()}")
    print(f"cover_url filled : {posts_df['cover_url'].notna().sum()}")
    print(f"url filled       : {posts_df['url'].notna().sum()}")
    print(f"\nTop 10 hashtags by post count:")
    print(posts_df["source_hashtag"].value_counts().head(10).to_string())
    print(f"\nAvg views   : {posts_df['views'].mean():,.0f}")
    print(f"Avg likes   : {posts_df['likes'].mean():,.0f}")
    print(f"Avg shares  : {posts_df['shares'].mean():,.0f}")
    print(f"\nPosts saved    : {OUTPUT_FILE}")
    print(f"Comments saved : {COMMENTS_FILE}")
    print("=" * 55)
    print("\nNext step: python tiktok_run2_final.py")
    tm.status()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    log.info("TikTok Run 1  - Full Collection Started")
    log.info(f"Total hashtags        : {len(HASHTAGS)}")
    log.info(f"Max posts per hashtag : {MAX_POSTS_PER_HASHTAG}")
    log.info(f"Max comments per post : {MAX_COMMENTS_PER_POST}")
    log.info(f"Target total          : ~5,000 posts")

    all_posts       = pd.DataFrame()
    all_comments    = pd.DataFrame()
    already_scraped = get_scraped_hashtags()
    remaining       = [h for h in HASHTAGS if h not in already_scraped]

    log.info(f"Already scraped : {len(already_scraped)}")
    log.info(f"Remaining       : {len(remaining)}")

    for i, hashtag in enumerate(remaining):
        posts_df, comments_df = scrape_hashtag(hashtag)

        if not posts_df.empty:
            all_posts    = pd.concat([all_posts,    posts_df],    ignore_index=True)
            all_comments = pd.concat([all_comments, comments_df], ignore_index=True)
            all_posts    = deduplicate_posts(all_posts)
            all_comments = deduplicate_comments(all_comments)
            save_progress(all_posts, all_comments)
            mark_hashtag_done(hashtag)

        if i < len(remaining) - 1:
            time.sleep(random.uniform(2, 4))

    print_summary(all_posts, all_comments)
    log.info("Run 1  Complete!")


if __name__ == "__main__":
    main()