# token_manager.py
# Shared module — import this in all run scripts
# Automatically rotates Apify tokens when one is exhausted

from dotenv import load_dotenv
from apify_client import ApifyClient
import requests
import os
import logging

load_dotenv()

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# LOAD ALL TOKENS FROM .env
# ─────────────────────────────────────────────

TOKENS = [
    os.getenv(f"APIFY_TOKEN_{i}")
    for i in range(1, 21)
    if os.getenv(f"APIFY_TOKEN_{i}")
]

if not TOKENS:
    raise ValueError(
        "No Apify tokens found in .env file!\n"
        "Add tokens like:\n"
        "  APIFY_TOKEN_1=apify_api_xxx\n"
        "  APIFY_TOKEN_2=apify_api_xxx\n"
    )

print(f"Loaded {len(TOKENS)} tokens = ${len(TOKENS) * 5} total budget")


# ─────────────────────────────────────────────
# TOKEN MANAGER CLASS
# ─────────────────────────────────────────────

class TokenManager:
    """
    Rotates through Apify tokens automatically.
    Switches to next token when current one is exhausted.

    Comment discovery:
      Each post item contains a 'commentsDatasetUrl' field pointing
      to a signed Apify URL for that post's comments dataset.
      We fetch each URL and attach the comments back to the post.
    """

    EXHAUSTION_KEYWORDS = [
        "bill", "limit", "credit", "quota",
        "insufficient", "exceeded", "balance",
        "payment", "upgrade", "usage"
    ]

    def __init__(self, tokens=TOKENS):
        self.tokens = tokens
        self.index  = 0
        self.client = ApifyClient(self.tokens[0])
        self.total  = len(tokens)
        log.info(f"TokenManager initialized: {self.total} tokens, ${self.total * 5} budget")
        print(f"Using token 1/{self.total} (${self.total * 5} total budget)")

    @property
    def current_token_number(self):
        return self.index + 1

    @property
    def remaining_tokens(self):
        return self.total - self.index

    @property
    def budget_used(self):
        return self.index * 5

    @property
    def budget_remaining(self):
        return self.remaining_tokens * 5

    def get_client(self):
        return self.client

    def next_token(self):
        self.index += 1
        if self.index >= self.total:
            raise RuntimeError(
                f"All {self.total} tokens exhausted! "
                f"Total spent: ${self.total * 5}"
            )
        self.client = ApifyClient(self.tokens[self.index])
        log.info(f"Switched to token {self.index + 1}/{self.total}")
        print(f"Token {self.index}/{self.total} exhausted -> "
              f"Using token {self.index + 1}/{self.total}")
        print(f"Budget remaining: ${self.budget_remaining}")

    def is_exhaustion_error(self, error):
        error_str = str(error).lower()
        return any(kw in error_str for kw in self.EXHAUSTION_KEYWORDS)

    def fetch_comments_for_post(self, post, max_comments):
        """
        Each post item has a 'commentsDatasetUrl' — a signed URL
        pointing to that post's comments dataset. Fetch it directly.
        Returns a list of comment dicts with video_id attached.
        """
        url = post.get("commentsDatasetUrl")
        if not url:
            return []

        video_id = post.get("id")

        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            comments = resp.json()

            if not isinstance(comments, list):
                log.warning(f"Unexpected comments format for {video_id}: {type(comments)}")
                return []

            result = []
            for c in comments[:max_comments]:
                c["_video_id"] = video_id   # attach parent video_id
                result.append(c)

            return result

        except Exception as e:
            log.warning(f"Failed to fetch comments for video {video_id}: {e}")
            return []

    def run_with_rotation(self, actor_id, run_input):
        """
        Run an Apify actor with automatic token rotation.
        Returns post items — comments are fetched separately in
        scrape_hashtag() via fetch_comments_for_post().
        Retries with next token if current one is exhausted.
        """
        for attempt in range(self.total - self.index):
            try:
                client = self.get_client()
                run    = client.actor(actor_id).call(run_input=run_input)
                items  = list(
                    client.dataset(run["defaultDatasetId"]).iterate_items()
                )
                log.info(f"Fetched {len(items)} post items from default dataset")
                return items

            except Exception as e:
                if self.is_exhaustion_error(e):
                    log.warning(f"Token {self.current_token_number} exhausted: {e}")
                    self.next_token()
                else:
                    log.error(f"Non-token error: {e}")
                    raise e

        raise RuntimeError("All tokens exhausted during rotation!")

    def status(self):
        print("\n" + "=" * 40)
        print("TOKEN STATUS")
        print("=" * 40)
        print(f"Total tokens     : {self.total}")
        print(f"Current token    : {self.current_token_number}")
        print(f"Tokens remaining : {self.remaining_tokens}")
        print(f"Budget used      : ${self.budget_used}")
        print(f"Budget remaining : ${self.budget_remaining}")
        print("=" * 40 + "\n")