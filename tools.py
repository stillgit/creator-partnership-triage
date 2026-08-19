from __future__ import annotations

from typing import Any

import pandas as pd

from analysis import MIN_POSTS


# A close-score caveat is shown when Tier 1 score ordering is not decisive.
# This is a product rule, not a confidence interval or significance test.
TIE_EPSILON = 0.03


# Only these Tier 1 metrics may be selected by the LLM.
# This prevents arbitrary analysis queries or unsupported score calculations.
EVALUABLE_METRICS = {
    "creator_opportunity_score": "creator opportunity score",
    "median_views": "median views",
    "median_interactions_per_view": "median interactions per view",
    "breakout_rate": "breakout rate",
}


class CreatorTools:
    """
    Validated, read-only queries over precomputed analytical DataFrames.

    This module never reads the raw CSV, calculates scores, calls an LLM,
    or renders UI. It only returns structured facts and computed caveats.
    """

    def __init__(self, analysis_results: dict[str, Any]) -> None:
        # Copy tables so tool calls cannot mutate app-level analytical state.
        self.ranked_creators: pd.DataFrame = analysis_results[
            "ranked_creators"
        ].copy()

        self.watchlist: pd.DataFrame = analysis_results[
            "watchlist"
        ].copy()

        self.creator_table: pd.DataFrame = analysis_results[
            "creator_table"
        ].copy()

        # Store fixed metadata that accompanies every tool response.
        self.eligible_pool_size = int(
            analysis_results["eligible_creator_count"]
        )

    @staticmethod
    def normalize_author_name(author_name: str) -> str:
        """
        Normalize a user-provided creator name for safe matching.

        The normalization exactly matches the analysis.py grouping key.
        """
        if not isinstance(author_name, str):
            raise ValueError("author_name must be a string.")

        normalized = author_name.strip().lstrip("@").casefold()

        if not normalized:
            raise ValueError("author_name cannot be blank.")

        return normalized

    @staticmethod
    def _to_json_value(value: Any) -> Any:
        """
        Convert Pandas/NumPy scalar values into JSON-compatible values.

        Tool output must remain serializable before it is passed to the LLM.
        """
        if pd.isna(value):
            return None

        if hasattr(value, "item"):
            value = value.item()

        if isinstance(value, bool):
            return value

        return value

    @classmethod
    def _records(cls, frame: pd.DataFrame) -> list[dict[str, Any]]:
        """Convert a DataFrame into a JSON-safe list of record dictionaries."""
        records: list[dict[str, Any]] = []

        for row in frame.to_dict(orient="records"):
            records.append(
                {
                    key: cls._to_json_value(value)
                    for key, value in row.items()
                }
            )

        return records

    def _metadata(self, metric_definition: str) -> dict[str, Any]:
        """Attach fixed evidence rules and metric definitions to every result."""
        return {
            "min_posts": MIN_POSTS,
            "eligible_pool_size": self.eligible_pool_size,
            "metric_definition": metric_definition,
        }

    def get_top_creators(
        self,
        tier: str,
        metric: str | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        """
        Return ranked Tier 1 creators or precomputed Tier 2 video leads.

        tier="evaluable" returns repeated-evidence creator results.
        tier="watchlist" returns limited-evidence individual-video leads.
        """
        # Reject unsupported tiers without raising an app-breaking error.
        if tier not in {"evaluable", "watchlist"}:
            return {
                "results": [],
                "caveats": [
                    "tier must be either 'evaluable' or 'watchlist'."
                ],
                "metadata": self._metadata(
                    "No results returned because tier was invalid."
                ),
            }

        # Keep response sizes compact and predictable for the LLM/UI.
        if not isinstance(limit, int) or not 1 <= limit <= 10:
            return {
                "results": [],
                "caveats": ["limit must be an integer from 1 to 10."],
                "metadata": self._metadata(
                    "No results returned because limit was invalid."
                ),
            }

        # Tier 2 always follows the fixed precomputed video-opportunity order.
        # It intentionally ignores arbitrary user-requested sorting metrics.
        if tier == "watchlist":
            columns = [
                "author_name",
                "sampled_videos",
                "views",
                "interactions_per_view",
                "primary_hashtag",
                "video_opportunity_score",
                "evidence_label",
                "why_surfaced",
                "next_action",
                "author_verified",
            ]

            result_frame = self.watchlist[columns].head(limit)

            return {
                "results": self._records(result_frame),
                "caveats": [
                    "Watchlist entries are individual-video validation "
                    "leads, not ranked creator-consistency results.",
                    "This export cannot establish total audience size, "
                    "future performance, or partnership suitability.",
                ],
                "metadata": self._metadata(
                    "Watchlist order uses precomputed video opportunity "
                    "score: 60% views percentile and 40% interactions "
                    "per view percentile across all supplied videos."
                ),
            }

        # Tier 1 supports only approved, transparent sorting metrics.
        if metric not in EVALUABLE_METRICS:
            allowed = ", ".join(EVALUABLE_METRICS)

            return {
                "results": [],
                "caveats": [
                    f"metric must be one of: {allowed}."
                ],
                "metadata": self._metadata(
                    "No results returned because metric was invalid."
                ),
            }

        # Include both the requested sort result and evidence needed to explain it.
        columns = [
            "author_name",
            "sampled_videos",
            "creator_opportunity_score",
            "median_views",
            "median_interactions_per_view",
            "breakout_rate",
            "best_video_views",
            "verified_status",
            "evidence_label",
            "why_surfaced",
            "next_action",
        ]

        result_frame = (
            self.ranked_creators.sort_values(
                by=metric,
                ascending=False,
            )
            .loc[:, columns]
            .head(limit)
        )

        return {
            "results": self._records(result_frame),
            "caveats": [
                "Rankings compare only creators with at least three "
                "sampled videos in this trending export.",
                "Observed results are not a complete creator history, "
                "audience estimate, or partnership-fit assessment.",
            ],
            "metadata": self._metadata(
                f"Tier 1 is sorted by {EVALUABLE_METRICS[metric]}."
            ),
        }

    def get_creator_profile(
        self,
        author_name: str,
    ) -> dict[str, Any]:
        """
        Return one creator's observed profile, eligibility status, and caveats.
        """
        # Convert malformed lookup input into a structured response.
        try:
            author_key = self.normalize_author_name(author_name)
        except ValueError as error:
            return {
                "results": [],
                "caveats": [str(error)],
                "metadata": self._metadata(
                    "No creator profile returned because input was invalid."
                ),
            }

        # Query only the precomputed creator-level table.
        profile = self.creator_table.loc[
            self.creator_table["author_key"] == author_key
        ].copy()

        if profile.empty:
            return {
                "results": [],
                "caveats": [
                    "No creator in the supplied export matches that name."
                ],
                "metadata": self._metadata(
                    "Creator lookups match normalized author names only."
                ),
            }

        profile_row = profile.iloc[0].to_dict()
        sampled_videos = int(profile_row["sampled_videos"])

        # Build a compact response containing only approved creator facts.
        result = {
            "author_name": self._to_json_value(
                profile_row["author_name"]
            ),
            "sampled_videos": sampled_videos,
            "median_views": self._to_json_value(
                profile_row["median_views"]
            ),
            "median_interactions_per_view": self._to_json_value(
                profile_row["median_interactions_per_view"]
            ),
            "breakout_rate": self._to_json_value(
                profile_row["breakout_rate"]
            ),
            "best_video_views": self._to_json_value(
                profile_row["best_video_views"]
            ),
            "verified_status": self._to_json_value(
                profile_row["verified_status"]
            ),
            "evidence_label": (
                f"{sampled_videos} sampled video"
                f"{'' if sampled_videos == 1 else 's'}"
                + (
                    " — repeated appearance evidence"
                    if sampled_videos >= MIN_POSTS
                    else " — below the 3-video ranking threshold"
                )
            ),
        }

        # Tier 1 score is returned only if the creator meets the fixed threshold.
        ranked_profile = self.ranked_creators.loc[
            self.ranked_creators["author_key"] == author_key
        ]

        if not ranked_profile.empty:
            result["creator_opportunity_score"] = self._to_json_value(
                ranked_profile.iloc[0]["creator_opportunity_score"]
            )

        caveats = [
            "This profile reflects only observed videos in the supplied "
            "trending export."
        ]

        if sampled_videos < MIN_POSTS:
            caveats.append(
                "This creator is a validation lead, not part of the "
                "repeated-evidence comparative ranking."
            )
        else:
            caveats.append(
                "Repeat appearance is stronger observed evidence than a "
                "single video, but it does not establish partnership fit."
            )

        return {
            "results": [result],
            "caveats": caveats,
            "metadata": self._metadata(
                "Creator profile shows observed reach, interactions per "
                "view, and breakout frequency from supplied video records."
            ),
        }

    def compare_creators(
        self,
        author_names: list[str],
    ) -> dict[str, Any]:
        """
        Compare exactly two named creators using precomputed observed metrics.
        """
        # Restrict comparisons to exactly two creator names.
        if (
            not isinstance(author_names, list)
            or len(author_names) != 2
            or not all(isinstance(name, str) for name in author_names)
        ):
            return {
                "results": [],
                "caveats": [
                    "author_names must be a list containing exactly two "
                    "creator-name strings."
                ],
                "metadata": self._metadata(
                    "No comparison returned because input was invalid."
                ),
            }

        # Normalize both lookup inputs consistently with analysis.py.
        try:
            author_keys = [
                self.normalize_author_name(name)
                for name in author_names
            ]
        except ValueError as error:
            return {
                "results": [],
                "caveats": [str(error)],
                "metadata": self._metadata(
                    "No comparison returned because input was invalid."
                ),
            }

        if author_keys[0] == author_keys[1]:
            return {
                "results": [],
                "caveats": [
                    "Choose two different creators for a comparison."
                ],
                "metadata": self._metadata(
                    "No comparison returned because both names matched."
                ),
            }

        # Retrieve profiles only from the creator-level aggregate table.
        comparison = self.creator_table.loc[
            self.creator_table["author_key"].isin(author_keys)
        ].copy()

        # Return a clear structured error if either name does not exist.
        if len(comparison) != 2:
            found = set(comparison["author_key"])
            missing = [
                author_names[index]
                for index, key in enumerate(author_keys)
                if key not in found
            ]

            return {
                "results": [],
                "caveats": [
                    "No creator in the supplied export matches: "
                    + ", ".join(missing)
                ],
                "metadata": self._metadata(
                    "Creator comparisons use normalized author names only."
                ),
            }

        # Add a score only where creators meet the Tier 1 evidence threshold.
        score_lookup = self.ranked_creators[
            ["author_key", "creator_opportunity_score"]
        ]

        comparison = comparison.merge(
            score_lookup,
            on="author_key",
            how="left",
        )

        comparison = comparison[
            [
                "author_name",
                "sampled_videos",
                "median_views",
                "median_interactions_per_view",
                "breakout_rate",
                "best_video_views",
                "verified_status",
                "creator_opportunity_score",
            ]
        ]

        caveats = [
            "Comparison reflects observed videos in the supplied trending "
            "export, not total audience reach or partnership fit."
        ]

        # Flag comparisons involving limited-evidence creators.
        if comparison["sampled_videos"].min() < MIN_POSTS:
            caveats.append(
                "At least one creator is below the 3-video ranking "
                "threshold, so their creator opportunity score is omitted."
            )

        # Flag close Tier 1 score results as non-decisive ordering.
        scores = comparison["creator_opportunity_score"].dropna().tolist()

        if len(scores) == 2 and abs(scores[0] - scores[1]) < TIE_EPSILON:
            caveats.append(
                "The two creator opportunity scores are within 0.03, so "
                "their overall ordering is non-decisive."
            )

        return {
            "results": self._records(comparison),
            "caveats": caveats,
            "metadata": self._metadata(
                "Comparison includes observed reach, interactions per view, "
                "breakout rate, and Tier 1 score when eligible."
            ),
        }