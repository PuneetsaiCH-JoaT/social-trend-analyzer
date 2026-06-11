import pandas as pd
import plotly.graph_objects as go


# ── Data loading ─────────────────────────────────────────────────────────────

def load_and_clean(filepath):
    """Load CSV and engineer time columns needed by all charts."""
    df = pd.read_csv(filepath)
    df["text_content"] = df["text_content"].fillna("")

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df.dropna(subset=["timestamp"], inplace=True)

    if df.empty:
        return df

    df["hour_block"] = df["timestamp"].dt.floor("h")
    df["hour"]       = df["timestamp"].dt.hour
    df["date"]       = df["timestamp"].dt.date
    df["hour_label"] = df["timestamp"].dt.strftime("%I %p")

    for col_a, col_b in [("like_count", "likes_count"), ("likes_count", "like_count")]:
        if col_a not in df.columns:
            df[col_a] = pd.to_numeric(df[col_b], errors="coerce").fillna(0) if col_b in df.columns else 0
        else:
            df[col_a] = pd.to_numeric(df[col_a], errors="coerce").fillna(0)

    if "author_username" not in df.columns:
        df["author_username"] = df.get("user_id", "unknown")

    if "shares_count" not in df.columns:
        df["shares_count"] = 0
    else:
        df["shares_count"] = pd.to_numeric(df["shares_count"], errors="coerce").fillna(0)

    return df


# ── Recency label ─────────────────────────────────────────────────────────────

def get_recency_label(df):
    """Return a human-readable content age string for the gauge subtitle."""
    if "timestamp" not in df.columns or df.empty:
        return ""
    try:
        now  = pd.Timestamp.now(tz="UTC")
        ages = (now - df["timestamp"]).dt.total_seconds() / 86400.0
        median_age = float(ages.median())

        if median_age < 1:
            return "Content age: < 1 day (very fresh)"
        elif median_age < 7:
            return f"Content age: {int(median_age)} days (this week)"
        elif median_age < 30:
            return f"Content age: {int(median_age)} days (this month)"
        elif median_age < 365:
            months = int(median_age / 30)
            return f"Content age: ~{months} month{'s' if months > 1 else ''}"
        else:
            years = median_age / 365.0
            return f"Content age: ~{years:.1f} years old ⚠️"
    except Exception:
        return ""


# ── Velocity chart ────────────────────────────────────────────────────────────

def plot_velocity_chart(df):
    """
    Post volume over time.

    Strategy:
      1. Group by hour — works well for dead/spread-out trends
      2. If only 1 hour block → group by minute (for very active trends)
      3. If only 1 minute block → show a summary bar chart
    """
    if df.empty:
        return _empty_figure("No data available")

    # Try hourly grouping first
    hourly = (
        df.groupby("hour_block").size()
        .reset_index(name="post_count")
        .sort_values("hour_block")
    )

    if len(hourly) >= 2:
        # Multiple hours of data — standard velocity chart
        first_half  = hourly["post_count"].iloc[: len(hourly) // 2].mean()
        second_half = hourly["post_count"].iloc[len(hourly) // 2:].mean()
        direction   = "📈 Growing" if second_half > first_half else "📉 Declining"
        color       = "#22c55e" if second_half > first_half else "#ef4444"
        fill_color  = "rgba(34,197,94,0.12)" if color == "#22c55e" else "rgba(239,68,68,0.12)"
        x_vals  = hourly["hour_block"]
        y_vals  = hourly["post_count"]
        x_title = "Time"
        y_title = "Posts per Hour"
    else:
        # All posts within same hour — try minute-level grouping
        df_copy = df.copy()
        df_copy["minute_block"] = df_copy["timestamp"].dt.floor("min")
        by_minute = (
            df_copy.groupby("minute_block").size()
            .reset_index(name="post_count")
            .sort_values("minute_block")
        )

        if len(by_minute) >= 2:
            # Multiple minutes — great for showing active trend velocity
            first_half  = by_minute["post_count"].iloc[: len(by_minute) // 2].mean()
            second_half = by_minute["post_count"].iloc[len(by_minute) // 2:].mean()
            direction   = "📈 Growing" if second_half >= first_half else "📉 Declining"
            color       = "#22c55e" if second_half >= first_half else "#ef4444"
            fill_color  = "rgba(34,197,94,0.12)" if color == "#22c55e" else "rgba(239,68,68,0.12)"
            x_vals  = by_minute["minute_block"]
            y_vals  = by_minute["post_count"]
            x_title = "Time (per minute)"
            y_title = "Posts per Minute"
        else:
            # All posts within same minute — show summary
            total_posts = len(df)
            direction = f"🔥 Very Active ({total_posts} posts in < 1 minute)"
            color = "#22c55e"
            fill_color = "rgba(34,197,94,0.12)"
            x_vals = ["Total Posts"]
            y_vals = [total_posts]
            x_title = ""
            y_title = "Post Count"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_vals, y=y_vals,
        mode="lines+markers", name="Activity",
        line=dict(color=color, width=3),
        fill="tozeroy", fillcolor=fill_color,
        hovertemplate="%{x} → %{y:.0f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=f"Post Velocity  |  {direction}", font=dict(size=15)),
        xaxis=dict(title=x_title),
        yaxis=dict(title=y_title),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        height=320, margin=dict(l=40, r=20, t=50, b=40),
        hovermode="x unified",
    )
    return fig



# ── Sentiment chart ───────────────────────────────────────────────────────────

def plot_sentiment_chart(df):
    if df.empty:
        return _empty_figure("No data available")

    if "sentiment" in df.columns:
        sentiment_counts = df["sentiment"].value_counts().reset_index()
        sentiment_counts.columns = ["sentiment", "count"]
    else:
        positive_words = ["inspired", "love", "amazing", "great", "fresh", "change"]
        negative_words = ["dying", "bored", "saturated", "spam", "fake", "tired"]

        def basic_sentiment(text):
            t = str(text).lower()
            if any(w in t for w in negative_words): return "negative"
            if any(w in t for w in positive_words): return "positive"
            return "neutral"

        df = df.copy()
        df["sentiment"] = df["text_content"].apply(basic_sentiment)
        sentiment_counts = df["sentiment"].value_counts().reset_index()
        sentiment_counts.columns = ["sentiment", "count"]

    color_map = {"positive": "#22c55e", "neutral": "#94a3b8", "negative": "#ef4444"}
    colors = [color_map.get(s, "#94a3b8") for s in sentiment_counts["sentiment"]]

    fig = go.Figure(go.Bar(
        x=sentiment_counts["sentiment"].str.capitalize(),
        y=sentiment_counts["count"],
        marker_color=colors,
        hovertemplate="%{x}: %{y} posts<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="Sentiment Distribution of Posts", font=dict(size=15)),
        xaxis_title="Sentiment", yaxis_title="Number of Posts",
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        height=300, margin=dict(l=40, r=20, t=50, b=40), showlegend=False,
    )
    return fig


# ── Gauge ─────────────────────────────────────────────────────────────────────

def plot_gauge(score, label="Creative Potential", recency_label=""):
    score = max(0, min(100, score))

    if score <= 33:
        color  = "#ef4444"
        advice = "Avoid — Trend is dying or too old"
    elif score <= 66:
        color  = "#f59e0b"
        advice = "Caution — Trend is saturating"
    else:
        color  = "#22c55e"
        advice = "Go! — Great time to post original content"

    subtitle = advice
    if recency_label:
        subtitle = f"{advice}<br><span style='font-size:11px;color:#888'>{recency_label}</span>"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        delta={"reference": 50, "increasing": {"color": "#22c55e"}},
        title={"text": f"{label}<br><span style='font-size:13px;color:gray'>{subtitle}</span>"},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar":  {"color": color},
            "bgcolor": "white",
            "steps": [
                {"range": [0,  33], "color": "rgba(239, 68, 68, 0.1)"},
                {"range": [33, 66], "color": "rgba(245,158, 11, 0.1)"},
                {"range": [66,100], "color": "rgba( 34,197, 94, 0.1)"},
            ],
            "threshold": {"line": {"color": color, "width": 4}, "thickness": 0.75, "value": score},
        },
    ))
    fig.update_layout(
        height=300, margin=dict(l=20, r=20, t=80, b=20),
        paper_bgcolor="rgba(0,0,0,0)", font=dict(size=14),
    )
    return fig


# ── Authenticity pie ──────────────────────────────────────────────────────────

def plot_authenticity_pie(df):
    if df.empty:
        return _empty_figure("No data available")

    df = df.copy()
    df["user_type"] = df["user_id"].apply(
        lambda uid: "Bot" if str(uid).startswith("bot_acc") else "Human"
    )
    counts = df["user_type"].value_counts().reset_index()
    counts.columns = ["type", "count"]

    fig = go.Figure(go.Pie(
        labels=counts["type"], values=counts["count"],
        marker_colors=["#ef4444", "#3b82f6"],
        hole=0.45, textinfo="label+percent",
        hovertemplate="%{label}: %{value} posts (%{percent})<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="Post Authenticity: Human vs Bot", font=dict(size=15)),
        height=300, margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)", showlegend=True,
    )
    return fig


# ── Engagement chart ──────────────────────────────────────────────────────────

def plot_engagement_chart(df):
    if df.empty:
        return _empty_figure("No data available")

    df = df.copy()
    for col in ("like_count", "likes_count", "shares_count"):
        if col not in df.columns: df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    use_hourly = "hour_block" in df.columns and df["hour_block"].nunique() >= 2

    if use_hourly:
        grouped = (
            df.groupby("hour_block")
            .agg(total_likes=("likes_count", "sum"), total_shares=("shares_count", "sum"))
            .reset_index().sort_values("hour_block")
        )
        x_vals  = grouped["hour_block"]
        x_title = "Time"
        hover_l = "%{x|%b %d %H:%M} — Likes: %{y}<extra></extra>"
        hover_s = "%{x|%b %d %H:%M} — Shares: %{y}<extra></extra>"
    else:
        df["bin"] = pd.cut(df.index, bins=min(10, len(df)), labels=False)
        grouped = (
            df.groupby("bin")
            .agg(total_likes=("likes_count", "sum"), total_shares=("shares_count", "sum"))
            .reset_index()
        )
        x_vals  = grouped["bin"]
        x_title = "Post Group"
        hover_l = "Group %{x} — Likes: %{y}<extra></extra>"
        hover_s = "Group %{x} — Shares: %{y}<extra></extra>"

    fig = go.Figure()
    fig.add_trace(go.Bar(x=x_vals, y=grouped["total_likes"],  name="Likes",
                         marker_color="#3b82f6", hovertemplate=hover_l))
    fig.add_trace(go.Bar(x=x_vals, y=grouped["total_shares"], name="Shares / Views",
                         marker_color="#8b5cf6", hovertemplate=hover_s))
    fig.update_layout(
        title=dict(text="Likes & Shares Per Hour", font=dict(size=15)),
        xaxis=dict(title=x_title), yaxis=dict(title="Count"),
        barmode="group",
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        height=300, margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


# ── Platform breakdown ────────────────────────────────────────────────────────

def plot_platform_breakdown(df):
    if df.empty or "platform" not in df.columns:
        return _empty_figure("No platform data")

    counts = df["platform"].value_counts().reset_index()
    counts.columns = ["platform", "count"]

    platform_colors = {
        "Instagram": "#e1306c", "YouTube": "#ff0000",
        "Twitter":   "#1da1f2", "X":       "#000000",
    }
    colors = [platform_colors.get(p, "#94a3b8") for p in counts["platform"]]

    fig = go.Figure(go.Bar(
        x=counts["platform"], y=counts["count"],
        marker_color=colors,
        hovertemplate="%{x}: %{y} posts<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="Posts by Platform", font=dict(size=15)),
        xaxis_title="Platform", yaxis_title="Post Count",
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        height=280, margin=dict(l=40, r=20, t=50, b=40), showlegend=False,
    )
    return fig


# ── Helper utilities ──────────────────────────────────────────────────────────

def get_trend_status(score):
    if score >= 65:
        return {"emoji": "🟢", "label": "Early / Fresh", "color": "green"}
    elif score >= 35:
        return {"emoji": "🟡", "label": "Saturated",     "color": "orange"}
    else:
        return {"emoji": "🔴", "label": "Dying",          "color": "red"}


def get_authenticity_badge(df):
    total = len(df)
    if total == 0 or "user_id" not in df.columns:
        return {"badge": "Unknown", "bot_pct": 0}
    bot_count = df["user_id"].apply(lambda x: str(x).startswith("bot_acc")).sum()
    bot_pct   = round((bot_count / total) * 100, 1)
    badge     = "Bot-Alert ⚠️" if bot_pct > 30 else "Human-Led ✅"
    return {"badge": badge, "bot_pct": bot_pct}


def _empty_figure(message="No data"):
    fig = go.Figure()
    fig.add_annotation(
        text=message, x=0.5, y=0.5, xref="paper", yref="paper",
        showarrow=False, font=dict(size=16, color="gray"),
    )
    fig.update_layout(
        height=280,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig
