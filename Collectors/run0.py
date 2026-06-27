"""
TikTok Data Collection - Run 0 (TEST)
Purpose : Verify data quality and format before main collection
Budget  : $5 (1 token)
Expected: ~500 posts + comments

Requirements:
    pip install apify-client pandas python-dotenv requests
"""

from dotenv import load_dotenv
from token_manager import TokenManager
import pandas as pd
import os
import logging
from datetime import datetime

# ─────────────────────────────────────────────
# LOAD ENV + TOKEN MANAGER
# ─────────────────────────────────────────────

load_dotenv()
tm = TokenManager()

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

OUTPUT_DIR            = "tiktok_data/run0"
OUTPUT_FILE           = os.path.join(OUTPUT_DIR, "run0_posts.csv")
COMMENTS_FILE         = os.path.join(OUTPUT_DIR, "run0_comments.csv")
LOG_FILE              = os.path.join(OUTPUT_DIR, "run0_log.txt")

MAX_POSTS_PER_HASHTAG = 100
MAX_COMMENTS_PER_POST = 10

os.makedirs(OUTPUT_DIR, exist_ok=True)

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
# TEST HASHTAGS — 5 only
# ─────────────────────────────────────────────

HASHTAGS = [
    "teenvaping",
    "vaping",
    "quitvaping",
    "vapingawareness",
    "nicotineaddiction",
]

# ─────────────────────────────────────────────
# SCRAPER
# ─────────────────────────────────────────────

def scrape_hashtag(hashtag):
    try:
        log.info(f"Scraping #{hashtag} ...")

        items = tm.run_with_rotation(
            actor_id  = "clockworks/tiktok-scraper",
            run_input = {
                "hashtags":                      [hashtag],
                "resultsPerPage":                MAX_POSTS_PER_HASHTAG,
                "shouldDownloadVideos":          False,
                "shouldDownloadCovers":          False,
                "shouldDownloadSubtitles":       False,
                "shouldDownloadSlideshowImages": False,
                "maxRequestRetries":             5,
                "shouldScrapeComments":          True,
                "commentsPerPost":               MAX_COMMENTS_PER_POST,
            }
        )

        if not items:
            log.warning(f"No data for #{hashtag}")
            return pd.DataFrame(), pd.DataFrame()

        posts, comments_all = [], []

        for item in items:
            video_id = item.get("id")

            posts.append({
                "video_id":         video_id,
                "url":              item.get("webVideoUrl"),
                "created_at":       item.get("createTimeISO"),
                "caption":          item.get("text"),
                "hashtags":         str(item.get("hashtags", [])),
                "mentions":         str(item.get("mentions", [])),
                "views":            item.get("playCount",    0),
                "likes":            item.get("diggCount",    0),
                "shares":           item.get("shareCount",   0),
                "comments_count":   item.get("commentCount", 0),
                "saves":            item.get("collectCount", 0),
                "duration_sec":     item.get("videoMeta",   {}).get("duration"),
                "author_id":        item.get("authorMeta",  {}).get("id"),
                "author_name":      item.get("authorMeta",  {}).get("name"),
                "author_followers": item.get("authorMeta",  {}).get("fans"),
                "author_verified":  item.get("authorMeta",  {}).get("verified"),
                "music_name":       item.get("musicMeta",   {}).get("musicName"),
                "music_author":     item.get("musicMeta",   {}).get("musicAuthor"),
                "source_hashtag":   hashtag,
                "scraped_at":       datetime.now().strftime("%Y-%m-%d %H:%M:%S"),

                # Multimodal placeholders (filled in later runs)
                "thumbnail_path":   None,
                "audio_path":       None,
                "video_path":       None,
                "whisper_text":     None,
                "ocr_text":         None,
                "clip_embedding":   None,
            })

            # Fetch comments from this post's own commentsDatasetUrl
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


# ─────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────

def print_summary(posts_df, comments_df):
    print("\n" + "=" * 50)
    print("RUN 0 TEST SUMMARY")
    print("=" * 50)
    print(f"Total posts    : {len(posts_df)}")
    print(f"Total comments : {len(comments_df)}")
    if not posts_df.empty:
        print(f"\nColumns collected:")
        for col in posts_df.columns:
            print(f"  - {col}")
        print(f"\nSample post:")
        print(posts_df.iloc[0][["video_id", "caption", "views", "likes"]].to_string())
        if not comments_df.empty:
            print(f"\nSample comment:")
            print(comments_df.iloc[0][["video_id", "comment_text", "likes"]].to_string())
        else:
            print("\nWARNING: No comments collected.")
    print("=" * 50)
    tm.status()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    log.info("TikTok Run 0 - Test Collection Started")
    all_posts, all_comments = pd.DataFrame(), pd.DataFrame()

    for hashtag in HASHTAGS:
        posts_df, comments_df = scrape_hashtag(hashtag)
        if not posts_df.empty:
            all_posts    = pd.concat([all_posts,    posts_df],    ignore_index=True)
            all_comments = pd.concat([all_comments, comments_df], ignore_index=True)

    all_posts.to_csv(OUTPUT_FILE,      index=False, encoding="utf-8")
    all_comments.to_csv(COMMENTS_FILE, index=False, encoding="utf-8")

    print_summary(all_posts, all_comments)
    log.info("Run 0 complete!")


if __name__ == "__main__":
    main()