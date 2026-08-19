from pathlib import Path

import pandas as pd
import streamlit as st

from analysis import MIN_POSTS, build_analysis
from llm import ask_gemini
from tools import CreatorTools


# The app expects the CSV in the same project folder as app.py.
CSV_PATH = Path("2026datathon_interview_data.csv")


def format_number(value: float | int) -> str:
    """Format view counts and other numeric totals for dashboard display."""
    if pd.isna(value):
        return "—"

    value = float(value)

    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"

    if value >= 1_000:
        return f"{value / 1_000:.1f}K"

    return f"{value:.0f}"


def format_percent(value: float) -> str:
    """Format a decimal proportion as a percentage."""
    if pd.isna(value):
        return "—"

    return f"{value:.1%}"


@st.cache_data
def load_dashboard_data() -> dict:
    """
    Build and cache deterministic data tables.

    Streamlit reruns the script after interactions, so caching avoids
    recalculating the Pandas analysis unnecessarily.
    """
    return build_analysis(CSV_PATH)


def prepare_ranked_creators_table(
    ranked_creators: pd.DataFrame,
) -> pd.DataFrame:
    """
    Format Tier 1 repeated-evidence creator results for display.

    This function changes display labels and number formatting only.
    It does not alter analytical scores.
    """
    table = ranked_creators.copy()

    table["Creator opportunity score"] = table[
        "creator_opportunity_score"
    ].round(3)

    table["Median views"] = table["median_views"].map(format_number)

    table["Median interactions per view"] = table[
        "median_interactions_per_view"
    ].map(format_percent)

    table["Breakout rate"] = table["breakout_rate"].map(format_percent)

    table["Best video views"] = table["best_video_views"].map(
        format_number
    )

    # Verification is context only and is never included in a score.
    table["Verified"] = table["verified_status"].map(
        lambda value: "Yes" if value else "No"
    )

    return table[
        [
            "author_name",
            "sampled_videos",
            "Creator opportunity score",
            "Median views",
            "Median interactions per view",
            "Breakout rate",
            "Best video views",
            "Verified",
            "why_surfaced",
            "next_action",
        ]
    ].rename(
        columns={
            "author_name": "Creator",
            "sampled_videos": "Sampled videos",
            "why_surfaced": "Why surfaced",
            "next_action": "Next action",
        }
    )


def prepare_watchlist_table(watchlist: pd.DataFrame) -> pd.DataFrame:
    """
    Format Tier 2 individual-video validation leads for display.

    This table deliberately excludes the Tier 1 creator opportunity score:
    watchlist creators have fewer than three sampled videos.
    """
    table = watchlist.copy()

    table["Views"] = table["views"].map(format_number)

    table["Interactions per view"] = table[
        "interactions_per_view"
    ].map(format_percent)

    table["Video opportunity score"] = table[
        "video_opportunity_score"
    ].round(3)

    table["Primary hashtag"] = table["primary_hashtag"].fillna(
        "(no primary hashtag)"
    )

    return table[
        [
            "author_name",
            "sampled_videos",
            "Views",
            "Interactions per view",
            "Primary hashtag",
            "Video opportunity score",
            "evidence_label",
            "why_surfaced",
            "next_action",
        ]
    ].rename(
        columns={
            "author_name": "Creator",
            "sampled_videos": "Sampled videos",
            "evidence_label": "Evidence",
            "why_surfaced": "Why surfaced",
            "next_action": "Next action",
        }
    )


def prepare_content_context_table(
    content_context: pd.DataFrame,
) -> pd.DataFrame:
    """
    Format recurring hashtag context for dashboard display.

    These rows are campaign hypotheses to validate, not ranked content
    recommendations or causal findings.
    """
    table = content_context.copy()

    table["Median views"] = table["median_views"].map(format_number)

    table["Median interactions per view"] = table[
        "median_interactions_per_view"
    ].map(format_percent)

    return table[
        [
            "primary_hashtag",
            "sampled_videos",
            "distinct_creators",
            "Median views",
            "Median interactions per view",
            "example_caption",
        ]
    ].rename(
        columns={
            "primary_hashtag": "Primary hashtag",
            "sampled_videos": "Sampled videos",
            "distinct_creators": "Distinct creators",
            "example_caption": "Example caption",
        }
    )


def render_methods_and_limitations() -> None:
    """Render fixed methodology and limitation disclosures."""
    with st.expander("Methods and limitations"):
        st.markdown(
            """
This analysis ranks observed performance within a 1,000-video trending
export. It cannot estimate follower base, total audience reach, follower
growth, true follower-based engagement, conversion, demographics, brand fit,
or brand safety because those fields are unavailable.

Only creators with at least three sampled videos are included in the
comparative creator ranking. Creators below that threshold appear in a
validation watchlist rather than as established creator opportunities.

The export's sampling method is unknown. Because it contains trending videos,
it may overrepresent high-performing content. Observed results should be
validated before outreach.
            """
        )

        st.markdown("### Scoring approach")

        st.markdown(
            """
- **Tier 1:** Creator opportunity score uses 40% median-view percentile,
  40% median-interactions-per-view percentile, and 20% breakout rate,
  calculated only among creators with at least three sampled videos.
- **Tier 2:** Individual video leads use 60% views percentile and 40%
  interactions-per-view percentile, calculated across all supplied videos.
- **Breakout video:** At least 218.8K observed views, the full-export
  75th-percentile threshold.
            """
        )


def render_question_and_answer(
    tools: CreatorTools,
    ranked_creators: pd.DataFrame,
) -> None:
    """
    Render bounded prompt buttons, a question input, and grounded Q&A output.

    Gemini receives only local-tool results; it does not receive raw CSV rows.
    """
    st.header("Ask about these results")

    st.caption(
        "Ask a follow-up about ranked creators or validation leads. Gemini "
        "uses approved local data tools and cannot browse, read raw CSV rows, "
        "or calculate new metrics."
    )

    # Use actual Tier 1 names so the comparison prompt always contains
    # valid creators from the current ranked table.
    comparison_names = ranked_creators["author_name"].head(2).tolist()

    if len(comparison_names) == 2:
        comparison_prompt = (
            f"How do {comparison_names[0]} and {comparison_names[1]} "
            "compare on reach and resonance?"
        )
    else:
        comparison_prompt = "Compare two ranked creators on reach and resonance."

    # Suggested prompts only fill the question box. They do not call Gemini
    # until the user presses the form submit button.
    prompt_columns = st.columns(2)

    if prompt_columns[0].button(
        "Repeat performers with highest typical reach",
        width="stretch",
    ):
        st.session_state.question = (
            "Which repeat performers have the highest typical reach?"
        )

    if prompt_columns[1].button(
        "Limited-evidence creators to validate first",
        width="stretch",
    ):
        st.session_state.question = (
            "Which single-video or limited-evidence creators should I "
            "validate first?"
        )

    if prompt_columns[0].button(
        "Compare two ranked creators",
        width="stretch",
    ):
        st.session_state.question = comparison_prompt

    if prompt_columns[1].button(
        "Who has the largest audience?",
        width="stretch",
    ):
        st.session_state.question = "Who has the largest audience?"

    # Allow the user to edit a suggested question or write a new one.
    with st.form("question_form"):
        question = st.text_input(
            "Question",
            key="question",
            placeholder=(
                "Example: Which repeat performers have the highest "
                "typical reach?"
            ),
        )

        submitted = st.form_submit_button("Ask grounded Q&A")

    # Only make the network/API request after explicit user submission.
    if submitted:
        with st.spinner("Checking grounded local evidence..."):
            response = ask_gemini(question, tools)

        # Save the answer so it persists across Streamlit reruns.
        st.session_state.last_qna_response = response
        st.session_state.last_qna_question = question

    # Show the most recently submitted answer, if there is one.
    response = st.session_state.get("last_qna_response")

    if response:
        if response["status"] == "ok":
            st.markdown("### Grounded answer")
            st.markdown(response["answer"])
        else:
            st.warning(response["answer"])


def main() -> None:
    """Run the one-screen Streamlit dashboard."""
    st.set_page_config(
        page_title="Creator Partnership Triage",
        page_icon="📊",
        layout="wide",
    )

    # Build deterministic analysis before rendering the UI.
    try:
        data = load_dashboard_data()
    except FileNotFoundError:
        st.error(
            "Could not find 2026datathon_interview_data.csv. "
            "Place it in the same folder as app.py."
        )
        st.stop()
    except (ValueError, KeyError) as error:
        st.error(f"Could not prepare the analytical tables: {error}")
        st.stop()

    # Tools query precomputed local DataFrames only.
    tools = CreatorTools(data)

    ranked_creators = data["ranked_creators"]
    watchlist = data["watchlist"]
    content_context = data["content_context"]

    single_creator_share = (
        data["single_video_creators"] / data["distinct_creators"]
    )

    # Dashboard headline and decision framing.
    st.title("Creator Partnership Triage")

    st.caption(
        "Evidence-aware outreach triage from a supplied trending-video "
        "export—not a universal creator ranking or forecasting model."
    )

    st.markdown(
        f"""
**{data["eligible_creator_count"]} of {data["distinct_creators"]} creators**
appeared at least {MIN_POSTS} times in this 91-day trending export. Repeat
appearance is the strongest consistency signal available in this sample.
        """
    )

    # Render the four headline metric cards.
    metric_columns = st.columns(4)

    metric_columns[0].metric(
        "Repeated-appearance creators",
        data["eligible_creator_count"],
        f"{MIN_POSTS}+ sampled videos",
    )

    metric_columns[1].metric(
        "Creators seen once",
        f"{single_creator_share:.0%}",
        f"{data['single_video_creators']} of {data['distinct_creators']}",
    )

    metric_columns[2].metric(
        "Median video views",
        format_number(data["median_views"]),
        "Typical observed video",
    )

    metric_columns[3].metric(
        "Breakout-view threshold",
        format_number(data["breakout_view_threshold"]),
        "75th percentile of views",
    )

    st.divider()

    # Tier 1: creators with repeated observed evidence.
    st.header("Ranked creator opportunities — 3+ sampled videos")

    st.caption(
        "Tier 1 compares repeated observed appearance using typical reach, "
        "interactions per view, and breakout frequency."
    )

    st.dataframe(
        prepare_ranked_creators_table(ranked_creators),
        width="stretch",
        hide_index=True,
    )

    st.divider()

    # Tier 2: individual video leads requiring more creator validation.
    st.header("Validate-first watchlist — creators below 3 sampled videos")

    st.caption(
        "Tier 2 ranks individual video leads, not creator consistency. "
        "Validate external history before treating these as established "
        "partnership opportunities."
    )

    st.dataframe(
        prepare_watchlist_table(watchlist),
        width="stretch",
        hide_index=True,
    )

    st.divider()

    # Hashtag context is a recurring pattern, not a causal recommendation.
    st.header("Recurring content context — hypotheses to validate")

    st.caption(
        "Recurring hashtag patterns from the export. These are possible "
        "campaign hypotheses, not causal content recommendations."
    )

    st.dataframe(
        prepare_content_context_table(content_context),
        width="stretch",
        hide_index=True,
    )

    st.divider()

    # Place grounded Q&A below the visible deterministic evidence tables.
    render_question_and_answer(tools, ranked_creators)

    # Keep methods visible, but compact, in an expandable panel.
    render_methods_and_limitations()


if __name__ == "__main__":
    main()