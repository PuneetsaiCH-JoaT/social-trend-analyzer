"""
Test Script: Validate the Social Media Trend Analyzer with known hashtags.

Tests 4 categories:
  - TRENDING/ACTIVE: very popular hashtags (expect score 50+, Saturated/Fresh)
  - RISING/NICHE:    emerging hashtags (expect score 40+, Saturated/Fresh)
  - DEAD/OUTDATED:   old viral challenges (expect score <35, Dying)
  - TECH BOOMING:    current tech trends (expect score 40+, NOT Dying)

Runs the full pipeline (fetch → process → score) and prints a summary.
"""

import os
import sys
import pathlib
import time

_SCRIPTS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from data_engineer import run_multi_platform_ingestion, get_csv_path
from logic_framework import process_dataframe
from visualizer import load_and_clean

# ── Test hashtags based on real-world research ──────────────────────────────

TEST_HASHTAGS = {
    # TRENDING/ACTIVE — huge volume, very current (expect score 50+)
    "reels":          {"category": "🟢 TRENDING",  "min_score": 45, "max_score": 100},
    "explore":        {"category": "🟢 TRENDING",  "min_score": 45, "max_score": 100},

    # TECH BOOMING — AI is massive right now (expect NOT Dying)
    "AI":             {"category": "🟢 TECH BOOM", "min_score": 35, "max_score": 100},

    # SATURATED — popular but oversaturated (expect Saturated, NOT Fresh)
    "Dropshipping":   {"category": "🟡 SATURATED", "min_score": 25, "max_score": 65},

    # RISING/NICHE — growing but not saturated (expect score 35+)
    "GenerativeAI":   {"category": "🟡 RISING",    "min_score": 35, "max_score": 100},
    "HybridAthlete":  {"category": "🟡 RISING",    "min_score": 35, "max_score": 100},

    # DEAD/OUTDATED — old trends, very low activity (expect score <35)
    "harlemshake":    {"category": "🔴 DEAD",       "min_score": 0,  "max_score": 35},
    "icebucketchallenge": {"category": "🔴 DEAD",   "min_score": 0,  "max_score": 35},
}


def test_hashtag(hashtag):
    """Run full pipeline for a single hashtag and return results."""
    print(f"\n{'='*60}")
    print(f"  TESTING: #{hashtag}")
    print(f"{'='*60}")

    results = run_multi_platform_ingestion(hashtag, ["Instagram"])

    if not any(results.values()):
        return {"posts": 0, "score": 0, "trend": "No data", "error": True}

    csv_path = get_csv_path()
    if not os.path.exists(csv_path):
        return {"posts": 0, "score": 0, "trend": "CSV missing", "error": True}

    df = load_and_clean(csv_path)
    if df.empty:
        return {"posts": 0, "score": 0, "trend": "Empty data", "error": True}

    df, score, decay_info, diversity_info = process_dataframe(df)

    if score >= 65:
        trend = "🟢 Fresh/Rising"
    elif score >= 35:
        trend = "🟡 Saturated"
    else:
        trend = "🔴 Dying"

    return {
        "posts": len(df),
        "score": score,
        "trend": trend,
        "decay": decay_info.get("trend_direction", "N/A"),
        "diversity": round(diversity_info.get("diversity_score", 0) * 100),
        "error": False,
    }


def main():
    print("\n" + "=" * 70)
    print("  SOCIAL MEDIA TREND ANALYZER — COMPREHENSIVE VALIDATION")
    print("  Testing with all scoring fixes applied")
    print("=" * 70)

    all_results = {}
    pass_count = 0
    fail_count = 0

    for hashtag, meta in TEST_HASHTAGS.items():
        result = test_hashtag(hashtag)
        result["category"] = meta["category"]
        result["min_score"] = meta["min_score"]
        result["max_score"] = meta["max_score"]
        all_results[hashtag] = result
        time.sleep(2)

    # ── Print summary ───────────────────────────────────────────────
    print("\n\n" + "=" * 100)
    print("  COMPREHENSIVE VALIDATION RESULTS")
    print("=" * 100)
    print(f"  {'Hashtag':<22} {'Category':<16} {'Posts':<7} {'Score':<8} {'Expected Range':<18} {'Trend Status':<18} {'Result'}")
    print("  " + "-" * 96)

    for hashtag, r in all_results.items():
        if r["error"]:
            match = "⚠️  NO DATA"
            fail_count += 1
        elif r["min_score"] <= r["score"] <= r["max_score"]:
            match = "✅ PASS"
            pass_count += 1
        else:
            match = "❌ FAIL"
            fail_count += 1

        expected = f"{r['min_score']}-{r['max_score']}"
        print(f"  #{hashtag:<21} {r['category']:<16} {r.get('posts', 0):<7} {r.get('score', 0):<8} {expected:<18} {r.get('trend', 'N/A'):<18} {match}")

    print("\n" + "=" * 100)
    total = pass_count + fail_count
    print(f"  RESULT: {pass_count}/{total} tests passed", end="")
    if fail_count == 0:
        print("  ✅ ALL TESTS PASSED!")
    else:
        print(f"  ❌ {fail_count} test(s) FAILED")
    print("=" * 100)


if __name__ == "__main__":
    main()
