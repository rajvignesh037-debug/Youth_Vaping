# Save as debug_apify.py in your Collectors folder and run it
from dotenv import load_dotenv
from token_manager import TokenManager
import json

load_dotenv()
tm = TokenManager()

items = tm.run_with_rotation(
    actor_id  = "clockworks/tiktok-scraper",
    run_input = {
        "postURLs":             ["https://www.tiktok.com/@bbcnews/video/7558184118001962262"],
        "resultsPerPage":       1,
        "shouldDownloadVideos": False,
        "shouldDownloadCovers": False,
        "shouldScrapeComments": False,
    }
)

if items:
    print(json.dumps(items[0], indent=2, default=str))
else:
    print("No items returned")