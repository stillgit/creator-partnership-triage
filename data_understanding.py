from pathlib import Path

import pandas as pd


# Path to the supplied TikTok trending-video export.
CSV_PATH = Path("2026datathon_interview_data.csv")


def main() -> None:
    # Load the CSV for exploration:
    # - video_id stays text because it is an identifier, not a numeric metric.
    # - upload_date is parsed into a datetime column for validation.
    df = pd.read_csv(
        CSV_PATH,
        dtype={"video_id": "string"},
        parse_dates=["upload_date"],
    )

    # Basic dataset structure and schema checks.
    print("Shape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types and non-null counts:")
    df.info()

    print("\nFirst five rows:")
    print(df.head())

    # Identify incomplete fields before making any analytical decisions.
    print("\nMissing values:")
    print(df.isna().sum().sort_values(ascending=False))

    # Check whether the supposed video identifier is unique.
    print("\nDuplicate video IDs:")
    print(df["video_id"].duplicated().sum())

    # Measure how much creator-level evidence is available in this export.
    print("\nDistinct creators:")
    print(df["author_name"].nunique())

    creator_counts = df["author_name"].value_counts()

    print("\nCreator sample-size distribution:")
    print(creator_counts.describe())

    # Summarize raw observed video performance.
    print("\nVideo performance summary:")
    print(
        df[
            ["views", "likes", "comments", "shares", "duration_sec"]
        ].describe()
    )

    # Calculate recorded viewer actions and normalize them by observed views.
    # The safe division guards against possible future rows with zero views.
    df["interactions"] = df["likes"] + df["comments"] + df["shares"]

    df["interactions_per_view"] = (
        df["interactions"]
        .div(df["views"].replace(0, pd.NA))
    )

    print("\nInteractions-per-view summary:")
    print(df["interactions_per_view"].describe())

    # Verification is context only; it will not be used in creator scoring.
    print("\nVerified author counts:")
    print(df["author_verified"].value_counts())

    # Examine how many creators have enough repeated observation
    # to support Tier 1 comparative ranking.
    print("\nCreators with two or more sampled videos:")
    print((creator_counts >= 2).sum())

    print("\nCreators with three or more sampled videos:")
    print((creator_counts >= 3).sum())

    print("\nTop creators by number of sampled videos:")
    print(creator_counts.head(15))

    print("\n--- Pre-implementation validation ---")

    # Reload a fresh copy for independent validation of loading,
    # normalization, dates, and the fixed breakout threshold.
    raw = pd.read_csv(
        CSV_PATH,
        dtype={"video_id": "string"},
        parse_dates=["upload_date"],
    )

    # Normalize lookup/grouping keys without altering the display name.
    normalized_author = (
        raw["author_name"]
        .astype("string")
        .str.strip()
        .str.lstrip("@")
        .str.casefold()
    )

    print("\nRaw distinct authors:", raw["author_name"].nunique())
    print("Normalized distinct authors:", normalized_author.nunique())

    # upload_date is already parsed because parse_dates was used above.
    parsed_dates = raw["upload_date"]

    print("\nInvalid upload dates:")
    print(parsed_dates.isna().sum())

    print("\nDate range:")
    print(parsed_dates.agg(["min", "max"]))

    # The full-export 75th percentile is the fixed breakout threshold
    # used later in the implementation.
    print("\n75th-percentile views:")
    print(raw["views"].quantile(0.75))

    print("\nTop creator counts after normalization:")
    print(normalized_author.value_counts().head(15))

    print("\nCreators with 3+ sampled videos after normalization:")
    print((normalized_author.value_counts() >= 3).sum())


# Run the exploratory audit only when this file is executed directly.
if __name__ == "__main__":
    main()