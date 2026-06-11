import os
import re
import math
import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

try:
    nltk.data.find("sentiment/vader_lexicon")
except LookupError:
    nltk.download("vader_lexicon", quiet=True)

sia = SentimentIntensityAnalyzer()


# ── Spam / bot detection ─────────────────────────────────────────────────────

def detect_comment_spam(text):
    if not isinstance(text, str) or pd.isna(text):
        return False
    return bool(re.search(r"(🚀|🔥|💎|💰|👉){3,}", text)) or bool(
        re.search(
            r"(check my bio|click the link|dm to collab|make money fast|follow me|"
            r"earn from home|free followers|link in bio|buy followers|get rich|"
            r"investment opportunity|crypto giveaway)",
            text, re.IGNORECASE
        )
    )


# ── Sentiment analysis ───────────────────────────────────────────────────────

def analyze_sentiment_vibe(df):
    sentiments = []
    for text in df["text_content"]:
        clean = str(text).strip()
        if not clean:
            sentiments.append("neutral")
            continue
        c = sia.polarity_scores(clean)["compound"]
        sentiments.append("positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral")
    df = df.copy()
    df["sentiment"] = sentiments
    return df


# ── Bot detection ────────────────────────────────────────────────────────────

def detect_bot_activity(df):
    df = df.copy()
    new_uids = []
    for idx, row in df.iterrows():
        text = str(row.get("text_content", ""))
        new_uids.append(f"bot_acc_spam_{idx}" if detect_comment_spam(text) else str(row.get("user_id", "target")))
    df["user_id"] = new_uids
    return df


# ── Sentiment Decay Analysis ─────────────────────────────────────────────────

def compute_sentiment_decay(df):
    """
    Compare sentiment in the FIRST half vs SECOND half of posts (sorted by time).

    Returns a dict with:
      - decay_score: float in [0.0, 1.0]
            1.0 = sentiment is stable or improving
            0.5 = neutral / no change
            0.0 = sentiment is rapidly decaying (positive → negative)
      - early_positive_pct: % positive in first half
      - late_positive_pct:  % positive in second half
      - trend_direction: "improving" / "stable" / "decaying"
    """
    result = {
        "decay_score": 0.5,
        "early_positive_pct": 0.0,
        "late_positive_pct": 0.0,
        "trend_direction": "stable",
    }

    if "sentiment" not in df.columns or "timestamp" not in df.columns or len(df) < 4:
        return result

    try:
        df_sorted = df.sort_values("timestamp").reset_index(drop=True)
        mid = len(df_sorted) // 2
        early = df_sorted.iloc[:mid]
        late  = df_sorted.iloc[mid:]

        early_pos = (early["sentiment"] == "positive").sum() / len(early)
        late_pos  = (late["sentiment"]  == "positive").sum() / len(late)
        early_neg = (early["sentiment"] == "negative").sum() / len(early)
        late_neg  = (late["sentiment"]  == "negative").sum() / len(late)

        # Sentiment shift: positive sentiment dropping or negative rising = decay
        pos_shift = late_pos - early_pos   # negative = losing positivity
        neg_shift = late_neg - early_neg   # positive = gaining negativity

        # Combined decay metric: range -2 to +2
        decay_raw = pos_shift - neg_shift  # positive = improving, negative = decaying

        # Normalize to 0-1
        decay_score = max(0.0, min(1.0, (decay_raw + 1.0) / 2.0))

        if decay_raw > 0.1:
            direction = "improving"
        elif decay_raw < -0.1:
            direction = "decaying"
        else:
            direction = "stable"

        result["decay_score"] = round(decay_score, 3)
        result["early_positive_pct"] = round(early_pos * 100, 1)
        result["late_positive_pct"]  = round(late_pos * 100, 1)
        result["trend_direction"]    = direction

    except Exception:
        pass

    return result


# ── Account Diversity & Astroturfing Detection ───────────────────────────────

def compute_account_diversity(df):
    """
    Check if posts come from diverse unique users (real trend)
    or concentrated from few repeated users (astroturfed / fake trend).

    Returns a dict with:
      - diversity_score: float in [0.0, 1.0]
            1.0 = all unique users (very organic)
            0.5 = moderate repetition
            0.0 = few users posting many times (astroturfing)
      - unique_users: count of unique usernames
      - total_posts: total posts
      - repeat_posters: list of usernames that posted more than once
      - is_astroturfed: True if diversity is suspiciously low
    """
    result = {
        "diversity_score": 1.0,
        "unique_users": 0,
        "total_posts": 0,
        "repeat_posters": [],
        "is_astroturfed": False,
    }

    if df.empty:
        return result

    col = "author_username" if "author_username" in df.columns else "user_id"
    users = df[col].astype(str)
    total = len(users)
    unique = users.nunique()

    # Diversity ratio: unique users / total posts
    diversity_ratio = unique / total if total > 0 else 1.0

    # Find repeat posters
    user_counts = users.value_counts()
    repeaters = user_counts[user_counts > 1].index.tolist()

    # Score: 100% unique = 1.0, 50% unique = 0.5, etc.
    diversity_score = min(1.0, diversity_ratio)

    # Astroturfing flag: if less than 50% unique users
    is_astroturfed = diversity_ratio < 0.50

    result["diversity_score"] = round(diversity_score, 3)
    result["unique_users"]    = unique
    result["total_posts"]     = total
    result["repeat_posters"]  = repeaters[:10]  # cap at 10
    result["is_astroturfed"]  = is_astroturfed

    return result


# ── Recency multiplier ───────────────────────────────────────────────────────

def compute_recency_multiplier(df):
    """
    Returns a float in [0.04, 1.0] that penalises old content.

    Apify returns accurate timestamps from Instagram, so we can use
    standard age-bucket logic reliably.
    """
    if "timestamp" not in df.columns:
        return 0.08

    try:
        now = pd.Timestamp.now(tz="UTC")
        ts  = pd.to_datetime(df["timestamp"], utc=True, errors="coerce").dropna()
        if ts.empty:
            return 0.08

        ages_days = (now - ts).dt.total_seconds() / 86400.0
        median_age = float(ages_days.median())

        # Standard age buckets from median
        if   median_age <= 7:   return 1.00
        elif median_age <= 30:  return 0.80
        elif median_age <= 90:  return 0.55
        elif median_age <= 180: return 0.35
        elif median_age <= 365: return 0.18
        elif median_age <= 730: return 0.08
        else:                   return 0.04

    except Exception:
        return 0.08


# ── Posting frequency analysis (key for trend detection) ─────────────────────

def compute_posting_frequency_score(df):
    """
    Analyze posting frequency to determine trend health.

    For a RISING trend:   Many posts packed into recent hours → high score
    For a DYING trend:    Few posts spread over many days → low score

    This is the KEY differentiator that the old API couldn't provide properly.
    """
    if "timestamp" not in df.columns or len(df) < 2:
        return 0.5

    try:
        ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce").dropna()
        if len(ts) < 2:
            return 0.5

        # Time span of all posts
        time_span_hours = (ts.max() - ts.min()).total_seconds() / 3600.0

        if time_span_hours < 0.1:
            # All posts within ~6 minutes = very active/fresh
            return 1.0

        # Posts per hour
        posts_per_hour = len(ts) / max(time_span_hours, 1.0)

        # Normalize: >2 posts/hour = very active, <0.04 = dead
        if posts_per_hour >= 2.0:      # 48+ posts/day  → very active
            freq = 1.0
        elif posts_per_hour >= 1.0:    # 24+ posts/day  → active
            freq = 0.85
        elif posts_per_hour >= 0.5:    # 12+ posts/day  → moderate
            freq = 0.7
        elif posts_per_hour >= 0.25:   # 6+ posts/day   → slow but alive
            freq = 0.5
        elif posts_per_hour >= 0.08:   # ~2 posts/day   → sluggish
            freq = 0.3
        elif posts_per_hour >= 0.04:   # ~1 post/day    → barely alive
            freq = 0.2
        else:                          # < 1 post/day   → dead
            freq = 0.1

        # ── Sample saturation adjustment ────────────────────────────
        # Apify free tier returns max ~24 posts per hashtag (one page).
        # If we received a full page AND posts are densely packed, the
        # true posting rate is higher than measured. Use a GRADUATED
        # boost — the tighter the posts are packed, the stronger the
        # boost. Spread-out posts (dead hashtags) get no boost.
        SCRAPER_PAGE_SIZE = 24
        if len(ts) >= SCRAPER_PAGE_SIZE:
            if time_span_hours <= 48:       # ≤ 2 days → very dense, full boost
                freq = min(1.0, freq * 1.5)
            elif time_span_hours <= 96:     # ≤ 4 days → moderate density
                freq = min(1.0, freq * 1.3)
            # > 4 days: no boost — posts are genuinely spread out

        # ── Short-span fill-rate correction ─────────────────────────
        # When posts are all within ~2 hours, frequency is always 1.0
        # regardless of actual popularity. In this case, the fill rate
        # (did we max out the scraper?) is the REAL signal:
        #   24/24 posts = mega-trending  → no penalty
        #   21/24 posts = just active    → slight penalty
        #   10/24 posts = niche          → larger penalty
        if time_span_hours < 2.0 and len(ts) < SCRAPER_PAGE_SIZE:
            fill_penalty = len(ts) / SCRAPER_PAGE_SIZE
            freq = freq * fill_penalty

        return freq

    except Exception:
        return 0.5


# ── Velocity direction (feeds into scoring) ─────────────────────────────────

def compute_velocity_direction(df):
    """
    Compare posting rate in the first half vs second half of the sample.
    Returns 'growing', 'declining', or 'stable'.

    This matches the velocity chart logic so the score aligns with
    what the user sees visually.
    """
    if "timestamp" not in df.columns or len(df) < 4:
        return "stable"

    try:
        ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce").dropna()
        if len(ts) < 4:
            return "stable"

        ts_sorted = ts.sort_values().reset_index(drop=True)
        mid = len(ts_sorted) // 2

        # Time span of each half
        first_span = (ts_sorted.iloc[mid - 1] - ts_sorted.iloc[0]).total_seconds()
        second_span = (ts_sorted.iloc[-1] - ts_sorted.iloc[mid]).total_seconds()

        if first_span <= 0 or second_span <= 0:
            return "stable"

        # Posts per second in each half
        first_rate = mid / first_span
        second_rate = (len(ts_sorted) - mid) / second_span

        ratio = second_rate / first_rate if first_rate > 0 else 1.0

        if ratio > 1.3:
            return "growing"
        elif ratio < 0.7:
            return "declining"
        else:
            return "stable"
    except Exception:
        return "stable"


# ── Scoring ──────────────────────────────────────────────────────────────────

def calculate_creative_potential_score(df):
    """
    Score 0–100, calibrated for Apify free-tier samples (~24 posts).

    Base score (max 100) is built from 7 components:
      - Authenticity    25 pts   (spam/bot detection)
      - Diversity       10 pts   (unique users)
      - Sentiment       20 pts   (positive vs negative)
      - Decay           10 pts   (sentiment trend over time)
      - Engagement      15 pts   (likes, log-scaled for small samples)
      - Fill Rate       10 pts   (did scraper return max results?)
      - Velocity Dir    10 pts   (is posting rate growing/declining?)

    Then multiplied by:
      - Posting Frequency (0.1–1.0):  the KEY trend health indicator
      - Recency (0.04–1.0):           penalises old content
    """
    total = len(df)
    if total == 0:
        return 50.0, {}, {}

    recency = compute_recency_multiplier(df)
    freq_score = compute_posting_frequency_score(df)
    decay_info = compute_sentiment_decay(df)
    diversity_info = compute_account_diversity(df)

    # 1. Authenticity (max 25 pts) — spam/bot text detection
    bot_count  = df["user_id"].apply(lambda u: str(u).startswith("bot_acc")).sum()
    auth_ratio = 1.0 - (bot_count / total)
    auth_score = auth_ratio * 25

    # 2. Account Diversity (max 10 pts) — unique users check
    diversity_score = diversity_info["diversity_score"] * 10

    # 3. Net Sentiment (max 20 pts) — reduced from 25 for small-sample reliability
    pos = (df["sentiment"] == "positive").sum()
    neg = (df["sentiment"] == "negative").sum()
    net = (pos - neg) / total  # range: -1 to 1
    sentiment_score = ((net + 1) / 2) * 20

    # 4. Sentiment Decay (max 10 pts) — is sentiment fading?
    decay_score = decay_info["decay_score"] * 10

    # 5. Engagement (max 15 pts, realistic log-scale)
    #    Old scale: log10/5.0 needed 100K avg likes to max → always near 0
    #    New scale: log10/3.0 maxes at ~1000 avg likes (realistic for Instagram)
    raw_eng = pd.to_numeric(
        df.get("like_count", df.get("likes_count", pd.Series([0]*total))),
        errors="coerce"
    ).fillna(0)
    avg_eng = max(0.0, float(raw_eng.mean()))
    if avg_eng > 0:
        normalized = min(1.0, math.log10(avg_eng + 1) / 3.0)  # ~1000 = max
        eng_score  = normalized * 15.0
    else:
        eng_score = 0.0

    # 6. Fill Rate (max 10 pts) — did we get the maximum results?
    #    Getting 24/24 posts = hashtag is at least moderately popular
    #    Getting 6/24 posts  = hashtag is genuinely sparse/dead
    EXPECTED_SAMPLE = 24
    fill_ratio = min(1.0, total / EXPECTED_SAMPLE)
    fill_score = fill_ratio * 10

    # 7. Velocity Direction (max 10 pts) — is posting rate accelerating?
    #    Moved from multiplier into base score for more predictable results
    velocity = compute_velocity_direction(df)
    if velocity == "growing":
        vel_score = 10.0
    elif velocity == "stable":
        vel_score = 5.0
    else:  # declining
        vel_score = 0.0

    # Base quality score (0-100 range)
    base_score = (auth_score + diversity_score + sentiment_score +
                  decay_score + eng_score + fill_score + vel_score)

    # Apply posting frequency and recency as multipliers
    final = base_score * freq_score * recency
    score = round(max(0.0, min(100.0, final)), 1)

    print(f"  📊 Score breakdown: base={base_score:.1f} "
          f"(auth={auth_score:.1f} div={diversity_score:.1f} sent={sentiment_score:.1f} "
          f"decay={decay_score:.1f} eng={eng_score:.1f} fill={fill_score:.1f} vel={vel_score:.1f}[{velocity}]) "
          f"× freq={freq_score:.2f} × recency={recency} → {score}")
    return score, decay_info, diversity_info


# ── Main pipeline ────────────────────────────────────────────────────────────

def process_dataframe(df):
    if df is None or df.empty:
        return df, 50.0, {}, {}
    df = df.copy()
    df["text_content"] = df["text_content"].fillna("")
    if "like_count" not in df.columns:
        df["like_count"] = pd.to_numeric(df.get("likes_count", 0), errors="coerce").fillna(0)
    if "author_username" not in df.columns:
        df["author_username"] = df.get("user_id", "unknown")
    df = detect_bot_activity(df)
    df = analyze_sentiment_vibe(df)
    score, decay_info, diversity_info = calculate_creative_potential_score(df)
    return df, score, decay_info, diversity_info


if __name__ == "__main__":
    _HERE = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(os.path.dirname(_HERE), "data", "live_trend_data.csv")
    if os.path.exists(csv_path):
        df_raw = pd.read_csv(csv_path)
        df_out, score, decay, diversity = process_dataframe(df_raw)
        total = len(df_out)
        bots  = df_out["user_id"].apply(lambda x: str(x).startswith("bot_acc")).sum()
        print(f"📊 Posts: {total} | Bots: {bots} | Score: {score}/100 | Recency: {compute_recency_multiplier(df_out)}")
        print(f"📉 Sentiment Decay: {decay}")
        print(f"👥 Account Diversity: {diversity}")
    else:
        print("⚠️  CSV not found — run data_engineer.py first.")
