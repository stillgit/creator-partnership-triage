from pathlib import Path

import pandas as pd


# Fixed assessment rules. These are deliberately not user-configurable because
# changing the comparison pool would change percentile-based creator rankings.
MIN_POSTS = 3
BREAKOUT_VIEW_THRESHOLD = 218_800


def load_data(path: str | Path) -> pd.DataFrame:
    """
    Load the supplied CSV while preserving identifiers and parsing dates.

    This function only reads data. It does not transform, score, display,
    or call external services.
    """
    return pd.read_csv(
        path,
        dtype={"video_id": "string"},
        parse_dates=["upload_date"],
    )


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Return a cleaned, defensively validated copy of the raw video data.

    This function creates all video-level derived metrics required by the
    dashboard and tools. Raw input remains unchanged.
    """
    # Preserve the raw DataFrame for inspectability and reproducibility.
    df = raw.copy()

    # Validate that the expected export schema is present.
    required_columns = [
        "views",
        "likes",
        "comments",
        "shares",
        "author_verified",
        "primary_hashtag",
        "music_name",
        "music_is_original",
        "duration_sec",
        "caption",
        "upload_date",
        "author_name",
        "video_id",
    ]

    missing_columns = sorted(set(required_columns) - set(df.columns))

    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {missing_columns}")

    # Retain defensive deduplication even though the supplied audit found none.
    df = df.drop_duplicates(subset="video_id").copy()

    # Performance metrics are required because no imputation is appropriate.
    performance_columns = ["views", "likes", "comments", "shares"]

    if df[performance_columns].isna().any().any():
        raise ValueError("Performance fields cannot contain missing values.")

    # Positive views are necessary for meaningful interactions-per-view values.
    if (df["views"] <= 0).any():
        raise ValueError("Views must be greater than zero.")

    # Date-based trend claims are excluded, but valid dates are still required.
    if df["upload_date"].isna().any():
        raise ValueError("Upload dates must be valid dates.")

    # Preserve a cleaned display name and create one normalized lookup key.
    df["author_name"] = df["author_name"].astype("string").str.strip()

    df["author_key"] = (
        df["author_name"]
        .str.lstrip("@")
        .str.casefold()
    )

    if df["author_key"].isna().any() or (df["author_key"] == "").any():
        raise ValueError("Author names cannot be blank.")

    # Missing hashtags are excluded from content-context analysis.
    df["primary_hashtag"] = (
        df["primary_hashtag"]
        .astype("string")
        .str.strip()
        .fillna("(no primary hashtag)")
    )

    # Missing captions are display-only and should not be used as model input.
    df["caption_display"] = (
        df["caption"]
        .astype("string")
        .fillna("(no caption available)")
    )

    # Calculate recorded viewer actions for each video.
    df["interactions"] = (
        df["likes"]
        + df["comments"]
        + df["shares"]
    )

    # This is intentionally named interactions_per_view, not engagement rate.
    # Follower counts are not available in the supplied export.
    df["interactions_per_view"] = (
        df["interactions"]
        .div(df["views"].replace(0, pd.NA))
    )

    # A breakout uses the fixed full-dataset 75th-percentile view threshold.
    df["breakout_video"] = df["views"] >= BREAKOUT_VIEW_THRESHOLD

    # Video-level percentiles are calculated across all supplied videos.
    # They are used only for Tier 2 watchlist ordering.
    df["views_percentile_all_videos"] = df["views"].rank(pct=True)

    df["interactions_per_view_percentile_all_videos"] = (
        df["interactions_per_view"].rank(pct=True)
    )

    # The Tier 2 score ranks individual video leads, not creators.
    df["video_opportunity_score"] = (
        0.60 * df["views_percentile_all_videos"]
        + 0.40 * df["interactions_per_view_percentile_all_videos"]
    )

    return df


def build_creator_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate cleaned video records into a single creator-level table.

    The table represents observed performance within this export only.
    """
    creator_table = (
        df.groupby(["author_key", "author_name"], as_index=False)
        .agg(
            sampled_videos=("video_id", "size"),
            median_views=("views", "median"),
            median_interactions_per_view=(
                "interactions_per_view",
                "median",
            ),
            breakout_rate=("breakout_video", "mean"),
            best_video_views=("views", "max"),
            verified_status=("author_verified", "max"),
        )
    )

    # Verification remains contextual; it is never included in a score.
    creator_table["verified_status"] = (
        creator_table["verified_status"].astype(bool)
    )

    return creator_table


def score_creators(
    creator_table: pd.DataFrame,
    min_posts: int = MIN_POSTS,
) -> pd.DataFrame:
    """
    Score Tier 1 creators with repeated observed appearance only.

    The score balances typical reach, typical interactions per view, and
    breakout frequency. Sample count is an eligibility gate, not a score input.
    """
    # The assessment requires a fixed three-video eligibility rule.
    if min_posts != MIN_POSTS:
        raise ValueError(
            f"min_posts is fixed at {MIN_POSTS} for this assessment."
        )

    # Tier 1 includes only creators meeting the repeated-evidence threshold.
    eligible = creator_table.loc[
        creator_table["sampled_videos"] >= min_posts
    ].copy()

    # Percentiles are calculated only within the 29-creator eligible pool.
    eligible["median_views_percentile"] = (
        eligible["median_views"].rank(pct=True)
    )

    eligible["median_interactions_per_view_percentile"] = (
        eligible["median_interactions_per_view"].rank(pct=True)
    )

    # Transparent creator opportunity score:
    # 40% typical reach + 40% typical resonance + 20% breakout frequency.
    eligible["creator_opportunity_score"] = (
        0.40 * eligible["median_views_percentile"]
        + 0.40 * eligible["median_interactions_per_view_percentile"]
        + 0.20 * eligible["breakout_rate"]
    )

    # Deterministic evidence labels and actions are generated in Python,
    # not by the LLM.
    eligible["evidence_label"] = (
        eligible["sampled_videos"].astype(str)
        + " sampled videos — repeated appearance evidence"
    )

    eligible["why_surfaced"] = (
        "Strong typical reach and viewer response across "
        + eligible["sampled_videos"].astype(str)
        + " sampled videos."
    )

    # Use the breakout explanation only where breakout performance is common.
    frequent_breakouts = eligible["breakout_rate"] >= 0.50

    eligible.loc[frequent_breakouts, "why_surfaced"] = (
        "Frequent breakout performance: "
        + eligible.loc[frequent_breakouts, "breakout_rate"]
        .map(lambda value: f"{value:.0%}")
        + " of sampled videos cleared 218.8K views."
    )

    eligible["next_action"] = (
        "Compare with another ranked creator, then validate audience "
        "and brand fit before outreach."
    )

    return eligible.sort_values(
        by="creator_opportunity_score",
        ascending=False,
    ).reset_index(drop=True)


def build_watchlist(
    df: pd.DataFrame,
    creator_table: pd.DataFrame,
    limit: int = 10,
) -> pd.DataFrame:
    """
    Return Tier 2 individual-video validation leads.

    Creators with fewer than three sampled videos are deliberately not given
    the Tier 1 creator opportunity score.
    """
    if not 1 <= limit <= 10:
        raise ValueError("limit must be between 1 and 10.")

    # Join each video to its creator's observed sample size.
    creator_evidence = creator_table[
        ["author_key", "sampled_videos"]
    ].copy()

    watchlist = df.merge(
        creator_evidence,
        on="author_key",
        how="left",
    )

    # Tier 2 is the complement of Tier 1.
    watchlist = watchlist.loc[
        watchlist["sampled_videos"] < MIN_POSTS
    ].copy()

    # Deterministic disclosure of limited creator-level evidence.
    watchlist["evidence_label"] = (
        watchlist["sampled_videos"].astype(int).astype(str)
        + " sampled video"
        + watchlist["sampled_videos"]
        .astype(int)
        .map(lambda count: "" if count == 1 else "s")
        + " — below the 3-video ranking threshold"
    )

    watchlist["why_surfaced"] = (
        "High-reach individual video in the full export; evidence is "
        "limited to "
        + watchlist["sampled_videos"].astype(int).astype(str)
        + " sampled video"
        + watchlist["sampled_videos"]
        .astype(int)
        .map(lambda count: "" if count == 1 else "s")
        + "."
    )

    watchlist["next_action"] = (
        "Collect more creator history before treating this as "
        "consistent performance."
    )

    # Keep only the fields needed by the dashboard and grounded tools.
    selected_columns = [
        "author_key",
        "author_name",
        "video_id",
        "sampled_videos",
        "views",
        "interactions_per_view",
        "primary_hashtag",
        "caption_display",
        "video_opportunity_score",
        "evidence_label",
        "why_surfaced",
        "next_action",
        "author_verified",
    ]

    # Sort by the already computed all-video percentile score.
    return (
        watchlist[selected_columns]
        .sort_values(
            by="video_opportunity_score",
            ascending=False,
        )
        .head(limit)
        .reset_index(drop=True)
    )


def build_content_context(
    df: pd.DataFrame,
    min_videos: int = 3,
    min_creators: int = 2,
    limit: int = 5,
) -> pd.DataFrame:
    """
    Build recurring hashtag context for campaign hypotheses to validate.

    This is not a content ranking, score input, or causal recommendation.
    """
    if min_videos < 1 or min_creators < 1 or limit < 1:
        raise ValueError(
            "min_videos, min_creators, and limit must be positive."
        )

    # Exclude missing hashtags from recurring-context analysis.
    content_rows = df.loc[
        df["primary_hashtag"] != "(no primary hashtag)"
    ].copy()

    # Aggregate recurring hashtag observations across creators and videos.
    content_context = (
        content_rows.groupby("primary_hashtag", as_index=False)
        .agg(
            sampled_videos=("video_id", "size"),
            distinct_creators=("author_key", "nunique"),
            median_views=("views", "median"),
            median_interactions_per_view=(
                "interactions_per_view",
                "median",
            ),
            example_caption=("caption_display", "first"),
        )
    )

    # Require repeated appearance across both videos and creators.
    content_context = content_context.loc[
        (content_context["sampled_videos"] >= min_videos)
        & (content_context["distinct_creators"] >= min_creators)
    ].copy()

    # Return only a compact set of recurring context hypotheses.
    return (
        content_context.sort_values(
            by=["sampled_videos", "median_views"],
            ascending=[False, False],
        )
        .head(limit)
        .reset_index(drop=True)
    )


def build_analysis(
    csv_path: str | Path,
) -> dict[str, pd.DataFrame | float | int]:
    """
    Build all precomputed deterministic tables used by the application.

    This is the only entry point app.py should need from this module.
    """
    raw = load_data(csv_path)
    df = clean_data(raw)
    creator_table = build_creator_table(df)
    ranked_creators = score_creators(creator_table)
    watchlist = build_watchlist(df, creator_table, limit=10)
    content_context = build_content_context(df)

    # Return raw numerical facts and prepared DataFrames for display/tools.
    return {
        "cleaned_videos": df,
        "creator_table": creator_table,
        "ranked_creators": ranked_creators,
        "watchlist": watchlist,
        "content_context": content_context,
        "total_videos": len(df),
        "distinct_creators": int(creator_table["author_key"].nunique()),
        "single_video_creators": int(
            (creator_table["sampled_videos"] == 1).sum()
        ),
        "eligible_creator_count": len(ranked_creators),
        "median_views": float(df["views"].median()),
        "breakout_view_threshold": BREAKOUT_VIEW_THRESHOLD,
    }