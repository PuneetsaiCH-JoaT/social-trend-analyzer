import os
import re
import pandas as pd
from dotenv import load_dotenv
from apify_client import ApifyClient
from datetime import timedelta

try:
    import streamlit as st
except ImportError:
    st = None

# Load .env from project root (one level above scripts/)
_HERE         = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))

# ── Canonical column schema shared by ALL modules ──────────────────────────
SCHEMA_COLUMNS = [
    "post_id", "platform", "timestamp", "text_content",
    "user_id", "author_username", "search_query",
    "account_age_days", "user_post_frequency",
    "like_count", "likes_count", "shares_count",
]


def clean_text(text):
    if not text:
        return ""
    text = re.sub(r"http\S+", "", text)
    # Remove special chars BUT keep emojis (Unicode ranges) for sentiment analysis
    # VADER uses emojis like 😍🔥👍 as positive and 😢😡💔 as negative signals
    text = re.sub(r"[^\w\s#@\U0001F300-\U0001FAFF\u2600-\u27BF\u200d\ufe0f]", "", text)
    return text.strip()


def get_csv_path():
    data_dir = os.path.join(_PROJECT_ROOT, "data")
    os.makedirs(data_dir, exist_ok=True)
    return os.path.join(data_dir, "live_trend_data.csv")


def clear_csv():
    """Delete the CSV so each new search starts with clean data."""
    csv_path = get_csv_path()
    if os.path.exists(csv_path):
        os.remove(csv_path)
        print("  🗑️  Cleared old CSV → fresh start for new search")


# ── Apify Instagram fetching ───────────────────────────────────────────────

def fetch_instagram_via_apify(hashtag, results_limit=24):
    """
    Fetch Instagram hashtag posts using the Apify Instagram Hashtag Scraper.

    Uses the free-tier actor: apify/instagram-hashtag-scraper
    Returns a list of post dicts from Apify.
    """
    token = os.getenv("APIFY_TOKEN")
    if not token and st is not None:
        try:
            token = st.secrets.get("APIFY_TOKEN", None)
        except Exception:
            pass
    if not token:
        print("❌ CRITICAL ERROR: Missing APIFY_TOKEN in .env!")
        print("   Add: APIFY_TOKEN=your_apify_token_here")
        return None

    clean_tag = hashtag.replace("#", "").strip()

    try:
        client = ApifyClient(token)

        run_input = {
            "hashtags": [clean_tag],
            "resultsLimit": results_limit,
        }

        print(f"  📡 Calling Apify Instagram Hashtag Scraper for: #{clean_tag}")
        print(f"      (This may take 15-30 seconds...)")

        run = client.actor("apify/instagram-hashtag-scraper").call(
            run_input=run_input,
            run_timeout=timedelta(seconds=120),
        )

        if run.status != "SUCCEEDED":
            print(f"  ❌ Apify run failed with status: {run.status}")
            return None

        items = list(client.dataset(run.default_dataset_id).iterate_items())
        print(f"  ✅ Apify returned {len(items)} posts for #{clean_tag}")
        return items

    except Exception as e:
        print(f"  ❌ Apify Error: {e}")
        return None


def parse_apify_posts(items, search_query):
    """
    Parse Apify instagram-hashtag-scraper response into our schema.

    Apify returns posts with keys:
        id, caption, likesCount, commentsCount, timestamp,
        ownerUsername, ownerId, hashtags, url, type, etc.
    """
    if not items:
        print(f"  ⚠️  No posts to parse for: {search_query}")
        return []

    rows = []
    for p in items:
        if not isinstance(p, dict):
            continue

        # Extract fields from Apify format
        caption = p.get("caption") or ""
        like_count = max(0, int(p.get("likesCount") or 0))
        comment_count = max(0, int(p.get("commentsCount") or 0))
        username = p.get("ownerUsername") or "unknown_user"
        owner_id = p.get("ownerId") or username
        timestamp = p.get("timestamp") or pd.Timestamp.now(tz="UTC").isoformat()
        post_id = p.get("id") or p.get("shortCode") or f"ig_{search_query}_{len(rows)}"

        rows.append({
            "post_id":             str(post_id),
            "platform":            "Instagram",
            "timestamp":           timestamp,
            "text_content":        clean_text(caption),
            "user_id":             str(owner_id),
            "author_username":     username,
            "search_query":        search_query,
            "account_age_days":    365,       # Apify doesn't provide this
            "user_post_frequency": 1.5,       # Apify doesn't provide this
            "like_count":          like_count,
            "likes_count":         like_count,
            "shares_count":        comment_count,  # Use comments as engagement proxy
        })

    print(f"  ✅ Parsed {len(rows)} Instagram posts for '{search_query}'")
    return rows


# ── Shared CSV writer ───────────────────────────────────────────────────────

def save_rows_to_csv(rows, append=False):
    """Write row-dicts to the shared CSV. Default append=False (overwrite)."""
    if not rows:
        return False

    df = pd.DataFrame(rows)

    for col in SCHEMA_COLUMNS:
        if col not in df.columns:
            df[col] = 0 if col in (
                "like_count", "likes_count", "shares_count",
                "account_age_days", "user_post_frequency"
            ) else ""

    df = df[SCHEMA_COLUMNS]
    csv_path = get_csv_path()

    try:
        file_exists  = os.path.exists(csv_path)
        write_header = (not append) or (not file_exists)
        mode         = "a" if (append and file_exists) else "w"
        df.to_csv(csv_path, index=False, mode=mode, header=write_header, encoding="utf-8")
        action = "Appended" if (append and file_exists) else "Wrote"
        print(f"  ✅ {action} {len(df)} rows → {csv_path}")
        return True
    except PermissionError:
        print(f"  ❌ Permission denied writing to {csv_path}")
        return False
    except Exception as e:
        print(f"  ❌ Error saving CSV: {e}")
        return False


# ── Multi-platform orchestrator ─────────────────────────────────────────────

def run_multi_platform_ingestion(search_query, platforms=None):
    """
    Fetch from every requested platform and write into ONE clean CSV.
    CSV is always cleared first — no data from previous searches bleeds in.
    """
    if platforms is None:
        platforms = ["Instagram"]

    clean_query = search_query.replace("#", "").strip()
    print(f"\n🚀 Multi-Platform Ingestion: '{clean_query}'  platforms={platforms}")

    # CRITICAL: always wipe CSV first so each search is isolated
    clear_csv()

    results      = {}
    is_first_write = True

    for platform in platforms:
        print(f"\n  [{platform}] Fetching…")
        rows = []

        try:
            if platform.lower() == "instagram":
                items = fetch_instagram_via_apify(clean_query)
                if items:
                    rows = parse_apify_posts(items, clean_query)
                else:
                    print(f"  ⚠️  Apify returned no data for '{clean_query}'")

            else:
                print(f"  ⚠️  Platform '{platform}' is not supported yet.")

        except Exception as e:
            print(f"  ❌ Error fetching {platform}: {e}")

        if rows:
            ok = save_rows_to_csv(rows, append=not is_first_write)
            results[platform] = ok
            if ok:
                is_first_write = False
        else:
            results[platform] = False

    succeeded = sum(results.values())
    print(f"\n✅ Ingestion complete: {succeeded}/{len(platforms)} platforms succeeded.")
    return results


def run_backend_ingestion(user_search_input, platform="Instagram"):
    """Single-platform legacy wrapper."""
    results = run_multi_platform_ingestion(user_search_input, [platform])
    return results.get(platform, False)


fetch_live_data = run_backend_ingestion


if __name__ == "__main__":
    print("🧪 Running local Data Engineer test…")
    run_multi_platform_ingestion("viral", ["Instagram"])
