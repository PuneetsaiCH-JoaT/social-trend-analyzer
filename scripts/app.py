import os
import sys
import pathlib
import streamlit as st
import pandas as pd

# ── Path fix ──────────────────────────────────────────────────────────────────
_SCRIPTS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from data_engineer import run_multi_platform_ingestion, get_csv_path
from logic_framework import process_dataframe
from visualizer import (
    load_and_clean,
    plot_gauge,
    plot_velocity_chart,
    plot_sentiment_chart,
    plot_authenticity_pie,
    plot_engagement_chart,
    get_trend_status,
    get_authenticity_badge,
    get_recency_label,
)

st.set_page_config(page_title="Social Trend Analyzer", layout="wide")


def run_pipeline(search_input: str):
    results = run_multi_platform_ingestion(search_input, ["Instagram"])

    if not any(results.values()):
        return None, None, results, {}, {}

    csv_path = get_csv_path()
    if not os.path.exists(csv_path):
        return None, None, results, {}, {}

    df = load_and_clean(csv_path)
    if df.empty:
        return None, None, results, {}, {}

    df, score, decay_info, diversity_info = process_dataframe(df)
    return df, score, results, decay_info, diversity_info


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Trend Controls")

search_input = st.sidebar.text_input(
    label="Enter target trend or hashtag",
    value="gaming",
    help="Type any trending topic (e.g., gaming, cricket, IPL). Works with or without #.",
)

analyze = st.sidebar.button("🔍 Analyze Now")

# ── MAIN ──────────────────────────────────────────────────────────────────────
if analyze:
    clean_search = search_input.replace("#", "").strip()

    if not clean_search:
        st.warning("Please enter a trend hashtag.")
        st.stop()

    with st.spinner(f"🌐 Fetching Instagram data for #{clean_search} via Apify…"):
        df, score, fetch_results, decay_info, diversity_info = run_pipeline(clean_search)

    if not fetch_results.get("Instagram"):
        st.warning(
            "⚠️ Could not fetch data from Instagram.\n\n"
            "Check your `.env` file:\n"
            "- `APIFY_TOKEN` must be your Apify API token\n"
            "- Confirm you have free credits at https://console.apify.com\n"
        )

    if df is None:
        st.error(
            "❌ No data could be fetched from Instagram.\n\n"
            "**Checklist:**\n"
            "1. Open your `.env` — `APIFY_TOKEN` must be valid\n"
            "2. Check your Apify free credits at https://console.apify.com\n"
            "3. Check your internet connection\n"
            "4. The hashtag may have very few posts"
        )
        st.stop()

    trend   = get_trend_status(score)
    badge   = get_authenticity_badge(df)
    r_label = get_recency_label(df)

    # ── Header ────────────────────────────────────────────────────────────
    st.subheader(f"Results for '#{clean_search}' on Instagram")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Trend Status",   f"{trend['emoji']} {trend['label']}")
    col2.metric("Authenticity",   badge["badge"])
    col3.metric("Creative Score", f"{score} / 100")
    col4.metric("Total Posts",    len(df))

    if r_label:
        if "year" in r_label:
            st.warning(f"⏳ {r_label} — Score is penalised for age.")
        elif "month" in r_label:
            st.info(f"📅 {r_label}")

    if trend["color"] == "green":
        st.success("🚀 Emerging Trend — Great time to post original content!")
    elif trend["color"] == "orange":
        st.warning("⚡ Saturated Trend — Add uniqueness to stand out.")
    else:
        st.error("⛔ Dying Trend — Low ROI, consider skipping.")

    # ── Stats row ─────────────────────────────────────────────────────────
    pos_pct   = round((df["sentiment"] == "positive").sum() / len(df) * 100, 1) if len(df) > 0 else 0
    neg_pct   = round((df["sentiment"] == "negative").sum() / len(df) * 100, 1) if len(df) > 0 else 0
    neu_pct   = round((df["sentiment"] == "neutral").sum() / len(df) * 100, 1) if len(df) > 0 else 0
    avg_likes = round(pd.to_numeric(df["like_count"], errors="coerce").fillna(0).mean(), 1)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Positive Sentiment", f"{pos_pct}%")
    s2.metric("Neutral Sentiment", f"{neu_pct}%")
    s3.metric("Negative Sentiment", f"{neg_pct}%")
    s4.metric("Avg Likes / Post",   avg_likes)

    # ── Charts ────────────────────────────────────────────────────────────
    left, right = st.columns([2, 1])

    with left:
        st.subheader("📈 Post Velocity")
        st.plotly_chart(plot_velocity_chart(df), use_container_width=True)

        st.subheader("💬 Sentiment Breakdown")
        st.plotly_chart(plot_sentiment_chart(df), use_container_width=True)

    with right:
        st.subheader("🎯 Creative Potential Score")
        st.plotly_chart(plot_gauge(score, recency_label=r_label), use_container_width=True)

        st.subheader("🤖 Authenticity")
        st.plotly_chart(plot_authenticity_pie(df), use_container_width=True)

    st.subheader("❤️ Likes & Comments Per Hour")
    st.plotly_chart(plot_engagement_chart(df), use_container_width=True)

    # ── Sentiment Decay Analysis ──────────────────────────────────────────
    st.subheader("📉 Sentiment Decay Analysis")
    st.caption("_How long will this trend last? — Compares sentiment in early vs recent posts._")
    if decay_info:
        d1, d2, d3 = st.columns(3)
        d1.metric("Early Posts (Positive %)", f"{decay_info.get('early_positive_pct', 0)}%")
        d2.metric("Recent Posts (Positive %)", f"{decay_info.get('late_positive_pct', 0)}%")
        direction = decay_info.get('trend_direction', 'stable')
        emoji = "📈" if direction == "improving" else "📉" if direction == "decaying" else "➡️"
        d3.metric("Sentiment Trend", f"{emoji} {direction.capitalize()}")

        if direction == "decaying":
            st.warning("⚠️ Sentiment is decaying — positive energy is fading. This trend may not last long.")
        elif direction == "improving":
            st.success("✅ Sentiment is improving — the trend is gaining positive momentum!")
        else:
            st.info("➡️ Sentiment is stable — no significant shift detected.")
    else:
        st.info("Not enough posts to analyze sentiment decay.")

    # ── Account Diversity (Astroturfing Detection) ────────────────────────
    st.subheader("👥 Account Diversity — Is This Trend Real or Fake?")
    st.caption("_Detects bot-driven astroturfing by checking account diversity and posting patterns._")
    if diversity_info:
        a1, a2, a3 = st.columns(3)
        a1.metric("Unique Users", f"{diversity_info.get('unique_users', 0)} / {diversity_info.get('total_posts', 0)}")
        div_pct = round(diversity_info.get('diversity_score', 1.0) * 100)
        a2.metric("Diversity Score", f"{div_pct}%")
        is_astro = diversity_info.get('is_astroturfed', False)
        a3.metric("Astroturfing Risk", "⚠️ HIGH" if is_astro else "✅ LOW")

        repeat = diversity_info.get('repeat_posters', [])
        if is_astro:
            st.error(f"🚨 Astroturfing detected! Less than 50% unique users. "
                     f"This trend may be artificially inflated by a small group of accounts.")
        elif repeat:
            st.warning(f"⚠️ {len(repeat)} user(s) posted multiple times: {', '.join(repeat[:5])}")
        else:
            st.success("✅ All posts from unique users — this trend appears organic and genuine.")
    else:
        st.info("Not enough data to analyze account diversity.")

    # ── Recommendation ────────────────────────────────────────────────────
    st.subheader("🧠 Recommendation")
    if trend["color"] == "green" and badge["badge"].startswith("Human"):
        st.success("✅ Post NOW. High reach potential with organic, human-led growth.")
    elif trend["color"] == "green" and badge["badge"].startswith("Bot"):
        st.warning("⚠️ Trend looks fresh but bot activity is high. Proceed cautiously.")
    elif trend["color"] == "orange":
        st.warning("⚡ Enter carefully. The trend is saturating — make your content unique.")
    else:
        st.error("⛔ Skip this trend. Engagement is declining and ROI is low.")

    # ── Raw Data ──────────────────────────────────────────────────────────
    with st.expander("🗃️ View Raw Data"):
        display_cols = [
            c for c in ["timestamp", "author_username", "text_content",
                         "like_count", "sentiment"]
            if c in df.columns
        ]
        st.dataframe(df[display_cols].reset_index(drop=True))

st.markdown("---")
st.caption("Social Media Trend Analyzer | Built with Streamlit & Apify | JNTUH Final Year Project 🚀")
