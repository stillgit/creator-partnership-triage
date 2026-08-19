from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analysis import MIN_POSTS, build_analysis
from llm import ask_gemini
from tools import CreatorTools


CSV_PATH = Path("2026datathon_interview_data.csv")


def format_number(value: float | int | None) -> str:
    """Format numeric totals for dashboard display."""
    if value is None or pd.isna(value):
        return "Not available"

    number = float(value)

    if number >= 1_000_000:
        return f"{number / 1_000_000:.1f}M"

    if number >= 1_000:
        return f"{number / 1_000:.1f}K"

    return f"{number:.0f}"


def format_percent(value: float | None) -> str:
    """Format a decimal proportion as a percentage."""
    if value is None or pd.isna(value):
        return "Not available"

    return f"{float(value):.1%}"


def green_number(text: str) -> str:
    """Highlight a fixed numerical value inside styled definition text."""
    return (
        "<strong style='color: #15803D; font-weight: 700;'>"
        f"{text}"
        "</strong>"
    )


@st.cache_data
def load_dashboard_data() -> dict[str, Any]:
    """Build and cache deterministic data tables."""
    return build_analysis(CSV_PATH)


def inject_dashboard_styles() -> None:
    """Apply consistent visual styling to dashboard expanders."""
    st.markdown(
        """
        <style>
        div[data-testid="stExpander"] {
            border: 1px solid #BFDBFE;
            border-radius: 0.55rem;
            background: #F8FBFF;
            margin-bottom: 0.85rem;
        }

        div[data-testid="stExpander"] details summary {
            background: #DBEAFE;
            border-radius: 0.48rem;
            color: #1E3A8A;
            font-weight: 700;
            padding: 0.65rem 0.9rem;
        }

        div[data-testid="stExpander"] details summary:hover {
            background: #BFDBFE;
            color: #1E40AF;
        }

        div[data-testid="stExpander"] details[open] summary {
            border-bottom: 1px solid #BFDBFE;
            border-radius: 0.48rem 0.48rem 0 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def prepare_ranked_creators_table(
    ranked_creators: pd.DataFrame,
) -> pd.DataFrame:
    """Format the Tier 1 creator table for display."""
    table = ranked_creators.copy()

    table["Opportunity score"] = table[
        "creator_opportunity_score"
    ].map(format_percent)

    table["Median views"] = table["median_views"].map(format_number)

    table["Interactions per view"] = table[
        "median_interactions_per_view"
    ].map(format_percent)

    table["Breakout rate"] = table["breakout_rate"].map(format_percent)

    table["Best video views"] = table["best_video_views"].map(
        format_number
    )

    return table[
        [
            "author_name",
            "sampled_videos",
            "Opportunity score",
            "Median views",
            "Interactions per view",
            "Breakout rate",
            "Best video views",
        ]
    ].rename(
        columns={
            "author_name": "Creator",
            "sampled_videos": "Sampled videos",
        }
    )


def prepare_watchlist_table(watchlist: pd.DataFrame) -> pd.DataFrame:
    """Format the Tier 2 individual-video watchlist for display."""
    table = watchlist.copy()

    table["Views"] = table["views"].map(format_number)

    table["Interactions per view"] = table[
        "interactions_per_view"
    ].map(format_percent)

    table["Video lead score"] = table[
        "video_opportunity_score"
    ].map(format_percent)

    table["Primary hashtag"] = table["primary_hashtag"].fillna(
        "No primary hashtag"
    )

    return table[
        [
            "author_name",
            "sampled_videos",
            "Views",
            "Interactions per view",
            "Primary hashtag",
            "Video lead score",
        ]
    ].rename(
        columns={
            "author_name": "Creator",
            "sampled_videos": "Creator videos in export",
        }
    )


def prepare_content_context_table(
    content_context: pd.DataFrame,
) -> pd.DataFrame:
    """Format recurring hashtag context for dashboard display."""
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


def render_prioritization_framework(data: dict[str, Any]) -> None:
    """Explain the decision framework in customer-facing language."""
    st.subheader("How this prioritizes outreach")

    st.info(
        """
A creator looks promising when the sampled videos show both strong reach and
strong viewer response. For creators seen repeatedly in this export, the tool
prioritizes typical performance across several videos instead of allowing one
viral post to determine the ranking. This helps focus partnership-validation
effort on leads with stronger observed evidence.
        """
    )

    st.markdown(
        f"""
### What {data["eligible_creator_count"]} of {data["distinct_creators"]} means

Most creators in this export appear only once. One strong video can identify a
lead, but it cannot show that the creator performs consistently. The
{data["eligible_creator_count"]} creators seen at least {MIN_POSTS} times form
the repeated-evidence group. They are the only creators compared using typical
reach, interactions per view, and breakout frequency.

Creators seen once or twice remain visible in the validate-first watchlist.
They can still be high-upside leads, but the next decision is to collect more
creator history before treating their observed video performance as consistent.
        """
    )


def render_definition_card(
    title: str,
    intro: str,
    items: list[tuple[str, str]],
) -> None:
    """Render a consistently styled expandable definitions card."""
    with st.expander(title):
        item_html = "".join(
            (
                "<div style='margin: 0.7rem 0;'>"
                f"<span style='font-weight: 700; color: #0F172A;'>{label}:</span> "
                f"<span style='color: #475569;'>{description}</span>"
                "</div>"
            )
            for label, description in items
        )

        st.markdown(
            (
                "<div style='border-left: 4px solid #2563EB; "
                "padding: 1rem 1.1rem; "
                "background: #F8FAFC; "
                "border-radius: 0 0.45rem 0.45rem 0; "
                "margin-top: 0.4rem;'>"
                "<div style='font-weight: 700; color: #0F172A; "
                "font-size: 1.02rem; margin-bottom: 0.5rem;'>"
                f"{intro}"
                "</div>"
                f"{item_html}"
                "</div>"
            ),
            unsafe_allow_html=True,
        )


def render_tier_one_definitions() -> None:
    """Explain Tier 1 columns in the dashboard evidence-card style."""
    render_definition_card(
        title="What the Tier 1 columns mean",
        intro=(
            "Tier 1 compares creators with repeated observed evidence: "
            f"at least {green_number('3 sampled videos')} in this export."
        ),
        items=[
            (
                "Creator",
                "The creator handle from the supplied export.",
            ),
            (
                "Sampled videos",
                "The number of that creator's videos included in the export. "
                f"At least {green_number('3')} are required for Tier 1 because "
                "repeated appearance provides more evidence than one observed "
                "video.",
            ),
            (
                "Opportunity score",
                "A relative prioritization score, not a probability of "
                "partnership success. It combines "
                f"{green_number('40%')} typical reach, "
                f"{green_number('40%')} interactions per view, and "
                f"{green_number('20%')} breakout frequency within the Tier 1 "
                "comparison pool.",
            ),
            (
                "Median views",
                "The middle observed view count across sampled videos. It "
                "represents typical observed reach and is less affected by "
                "one viral outlier than an average.",
            ),
            (
                "Interactions per view",
                "Likes, comments, and shares divided by views. It represents "
                "recorded viewer response conditional on observed views.",
            ),
            (
                "Breakout rate",
                "The share of sampled videos with at least "
                f"{green_number('218.8K observed views')}, the full-export "
                "breakout benchmark.",
            ),
            (
                "Best video views",
                "The creator's highest observed video-view count. It adds "
                "context but is not the primary reach score.",
            ),
            (
                "Evidence reminder",
                "Sampled-video count is an evidence gate, not a score "
                "component. A creator with "
                f"{green_number('28 observed videos')} has more history than "
                f"one with {green_number('3')}, even if the 3-video creator "
                "has a higher current score.",
            ),
        ],
    )


def render_tier_two_definitions() -> None:
    """Explain Tier 2 columns in the dashboard evidence-card style."""
    render_definition_card(
        title="What the Tier 2 columns mean",
        intro=(
            "Tier 2 surfaces individual-video validation leads from creators "
            f"with fewer than {green_number('3 sampled videos')} in this "
            "export."
        ),
        items=[
            (
                "Creator",
                "The creator associated with the highlighted video.",
            ),
            (
                "Creator videos in export",
                "The number of videos from this creator included in the "
                "export. Fewer than "
                f"{green_number('3')} means the available history cannot "
                "support a creator-consistency claim.",
            ),
            (
                "Views",
                "The observed views for the highlighted individual video.",
            ),
            (
                "Interactions per view",
                "Likes, comments, and shares divided by observed views for "
                "the highlighted video.",
            ),
            (
                "Primary hashtag",
                "Creative context from the highlighted video. It is not used "
                "to calculate the creator or video score.",
            ),
            (
                "Video lead score",
                "A relative individual-video prioritization score: "
                f"{green_number('60%')} views percentile and "
                f"{green_number('40%')} interactions-per-view percentile "
                f"across all {green_number('1,000 supplied videos')}.",
            ),
            (
                "Evidence reminder",
                "A high score indicates a strong observed video, not proof "
                "that the creator will perform consistently, has a large "
                "audience, or is a suitable partnership fit.",
            ),
        ],
    )


def render_content_context_definitions() -> None:
    """Explain content-context columns in the dashboard evidence-card style."""
    render_definition_card(
        title="What the content context columns mean",
        intro=(
            "These are recurring hashtag patterns in the export and possible "
            "creative hypotheses to validate, not causal recommendations."
        ),
        items=[
            (
                "Primary hashtag",
                "The recurring hashtag used as content context.",
            ),
            (
                "Sampled videos",
                "The number of supplied videos using that primary hashtag.",
            ),
            (
                "Distinct creators",
                "The number of different creators represented by the hashtag.",
            ),
            (
                "Median views",
                "The middle observed view count among supplied videos using "
                "the hashtag.",
            ),
            (
                "Median interactions per view",
                "The middle recorded viewer-response rate among supplied "
                "videos using the hashtag.",
            ),
            (
                "Example caption",
                "One caption from a video using the hashtag, included only "
                "to provide creative context.",
            ),
            (
                "Interpretation",
                "These patterns do not prove a hashtag caused performance and "
                "should not be treated as content recommendations.",
            ),
        ],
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
- **Tier 1 creator ranking:** 40% median-view percentile, 40% median
  interactions-per-view percentile, and 20% breakout rate.
- **Tier 2 video watchlist:** 60% views percentile and 40% interactions-per-
  view percentile, calculated across all supplied videos.
- **Breakout video:** At least 218.8K observed views, the full-export
  75th-percentile threshold.
            """
        )


def assign_creator_quadrants(
    ranked_creators: pd.DataFrame,
) -> tuple[pd.DataFrame, float, float]:
    """
    Classify Tier 1 creators by relative reach and viewer response.

    Reference lines are medians within the fixed Tier 1 pool. They are visual
    comparison aids only and do not change scores or rankings.
    """
    chart_data = ranked_creators.copy()

    reach_reference = float(chart_data["median_views"].median())
    response_reference = float(
        chart_data["median_interactions_per_view"].median()
    )

    def determine_quadrant(row: pd.Series) -> str:
        high_reach = row["median_views"] >= reach_reference
        high_response = (
            row["median_interactions_per_view"] >= response_reference
        )

        if high_reach and high_response:
            return "Prioritize validation"

        if high_reach:
            return "Reach-led candidates"

        if high_response:
            return "Response-led candidates"

        return "Lower observed priority"

    chart_data["decision_group"] = chart_data.apply(
        determine_quadrant,
        axis=1,
    )

    return chart_data, reach_reference, response_reference


def render_creator_decision_matrix(
    ranked_creators: pd.DataFrame,
) -> None:
    """Render the optional Tier 1 decision matrix."""
    with st.expander("Where should we validate next?", expanded=False):
        st.markdown(
            """
### What decision does this support?

Use this matrix when two creators have different strengths and you need to
decide **why** one should receive partnership-validation effort before another.

The Tier 1 ranking gives one combined priority score. This view makes the
tradeoff behind that score visible:

- **Move right** for stronger typical reach: higher median views across the
  creator's sampled videos.
- **Move up** for stronger viewer response: more interactions per view.
- **Look for green points in the upper-right** when you want creators with
  both stronger observed reach and stronger observed viewer response.
- **Use circle size as evidence context:** larger circles mean more sampled
  videos in this export, not a score bonus.
            """
        )

        st.info(
            """
**How to use the result:** Start with the green upper-right group when the
goal is to find the clearest all-around validation priorities. Review blue
reach-led creators when campaign scale is the primary objective. Review purple
response-led creators when audience response or community resonance matters
more. The matrix does not prove audience size, future results, or partnership
fit.
            """
        )

        chart_data, reach_reference, response_reference = (
            assign_creator_quadrants(ranked_creators)
        )

        chart_data["Creator"] = (
            "@" + chart_data["author_name"].astype(str)
        )

        chart_data["Typical reach"] = chart_data["median_views"]
        chart_data["Viewer response"] = (
            chart_data["median_interactions_per_view"] * 100
        )
        chart_data["Opportunity score"] = (
            chart_data["creator_opportunity_score"] * 100
        )
        chart_data["Sampled videos"] = chart_data["sampled_videos"]
        chart_data["Breakout rate"] = chart_data["breakout_rate"] * 100
        chart_data["Best video views"] = chart_data["best_video_views"]

        group_colors = {
            "Prioritize validation": "#15803D",
            "Reach-led candidates": "#2563EB",
            "Response-led candidates": "#7C3AED",
            "Lower observed priority": "#64748B",
        }

        figure = px.scatter(
            chart_data,
            x="Typical reach",
            y="Viewer response",
            color="decision_group",
            size="Sampled videos",
            hover_name="Creator",
            hover_data={
                "Typical reach": ":,.0f",
                "Viewer response": ":.1f",
                "Opportunity score": ":.1f",
                "Sampled videos": True,
                "Breakout rate": ":.1f",
                "Best video views": ":,.0f",
                "decision_group": False,
            },
            color_discrete_map=group_colors,
            size_max=36,
            labels={
                "Typical reach": "Typical reach: median views",
                "Viewer response": (
                    "Viewer response: interactions per view (%)"
                ),
                "decision_group": "Observed pattern",
                "Sampled videos": "Sampled videos",
                "Opportunity score": "Opportunity score (%)",
                "Breakout rate": "Breakout rate (%)",
                "Best video views": "Best observed video views",
            },
            category_orders={
                "decision_group": [
                    "Prioritize validation",
                    "Reach-led candidates",
                    "Response-led candidates",
                    "Lower observed priority",
                ]
            },
        )

        top_creators = chart_data.nlargest(
            5,
            "creator_opportunity_score",
        ).copy()

        figure.add_trace(
            go.Scatter(
                x=top_creators["Typical reach"],
                y=top_creators["Viewer response"],
                mode="text",
                text=top_creators["Creator"],
                textposition="top center",
                textfont={
                    "size": 11,
                    "color": "#0F172A",
                },
                hoverinfo="skip",
                showlegend=False,
            )
        )

        figure.add_vline(
            x=reach_reference,
            line_dash="dash",
            line_color="#94A3B8",
            line_width=1,
        )

        figure.add_hline(
            y=response_reference * 100,
            line_dash="dash",
            line_color="#94A3B8",
            line_width=1,
        )

        max_reach = float(chart_data["Typical reach"].max())
        max_response = float(chart_data["Viewer response"].max())

        figure.add_annotation(
            x=max_reach,
            y=max_response,
            text="<b>Prioritize<br>validation</b>",
            showarrow=False,
            xanchor="right",
            yanchor="top",
            font={
                "color": "#15803D",
                "size": 13,
            },
            bgcolor="rgba(240, 253, 244, 0.88)",
            bordercolor="#BBF7D0",
            borderwidth=1,
            borderpad=5,
        )

        figure.add_annotation(
            x=max_reach,
            y=response_reference * 100,
            text="<b>Reach-led<br>candidates</b>",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font={
                "color": "#2563EB",
                "size": 13,
            },
            bgcolor="rgba(239, 246, 255, 0.88)",
            bordercolor="#BFDBFE",
            borderwidth=1,
            borderpad=5,
        )

        figure.add_annotation(
            x=reach_reference,
            y=max_response,
            text="<b>Response-led<br>candidates</b>",
            showarrow=False,
            xanchor="left",
            yanchor="top",
            font={
                "color": "#7C3AED",
                "size": 13,
            },
            bgcolor="rgba(245, 243, 255, 0.88)",
            bordercolor="#DDD6FE",
            borderwidth=1,
            borderpad=5,
        )

        figure.add_annotation(
            x=reach_reference,
            y=response_reference * 100,
            text="<b>Lower observed<br>priority</b>",
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            font={
                "color": "#64748B",
                "size": 13,
            },
            bgcolor="rgba(248, 250, 252, 0.88)",
            bordercolor="#CBD5E1",
            borderwidth=1,
            borderpad=5,
        )

        figure.update_traces(
            marker={
                "line": {
                    "width": 1,
                    "color": "white",
                },
                "opacity": 0.85,
            },
            selector={
                "mode": "markers",
            },
        )

        figure.update_layout(
            height=550,
            margin={
                "l": 10,
                "r": 10,
                "t": 30,
                "b": 10,
            },
            legend={
                "title": "Observed pattern",
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "left",
                "x": 0,
            },
            xaxis={
                "type": "log",
                "tickformat": "~s",
            },
            yaxis={
                "ticksuffix": "%",
            },
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
        )

        st.plotly_chart(
            figure,
            width="stretch",
            config={
                "displayModeBar": False,
            },
        )

        st.markdown(
            """
### What each color means

- **Green => Prioritize validation:** Above the Tier 1 middle value on both
  typical reach and viewer response. These are the clearest all-around leads
  for external audience and brand-fit validation.
- **Blue => Reach-led candidates:** Above the middle value for typical reach,
  but below it for viewer response. Consider these when campaign scale is more
  important than response depth.
- **Purple => Response-led candidates:** Above the middle value for viewer
  response, but below it for typical reach. Consider these when a highly
  responsive audience may matter more than broad observed reach.
- **Gray => Lower observed priority:** Below the Tier 1 middle value on both
  displayed measures. This does not mean the creator is unsuitable; it means
  other repeated-evidence creators have stronger observed performance on these
  two measures in this export.
            """
        )

        st.caption(
            "The dashed lines show the middle Tier 1 values, not pass/fail "
            "standards. This matrix compares only creators with at least 3 "
            "sampled videos and does not establish total audience size, "
            "future performance, or partnership fit."
        )


def render_creator_profile_selector(
    ranked_creators: pd.DataFrame,
) -> None:
    """Render a searchable, collapsed Tier 1 creator profile selector."""
    with st.expander(
        "Review a Tier 1 creator profile",
        expanded=False,
    ):
        st.markdown(
            """
Search for a creator handle to inspect the observed evidence behind a Tier 1
creator. This profile does not add information outside the supplied export and
does not replace external audience, brand-fit, or safety validation.
            """
        )

        creator_names = ranked_creators["author_name"].tolist()

        selected_creator = st.selectbox(
            "Search for a repeated-evidence creator",
            options=creator_names,
            format_func=lambda name: f"@{name}",
            key="tier_one_profile_selector",
            help=(
                "Click the field and start typing a creator handle to filter "
                "the list."
            ),
        )

        profile = ranked_creators.loc[
            ranked_creators["author_name"] == selected_creator
        ].iloc[0]

        with st.container(border=True):
            st.markdown(f"### @{profile['author_name']}")

            verified_status = profile.get("verified_status", "Not available")

            st.caption(
                f"{int(profile['sampled_videos'])} sampled videos in this "
                f"export • Verified status: {verified_status}"
            )

            first_row = st.columns(3)

            first_row[0].metric(
                "Typical reach",
                format_number(profile["median_views"]),
                "Median observed views",
            )

            first_row[1].metric(
                "Viewer response",
                format_percent(profile["median_interactions_per_view"]),
                "Interactions per view",
            )

            first_row[2].metric(
                "Opportunity score",
                format_percent(profile["creator_opportunity_score"]),
                "Relative Tier 1 priority",
            )

            second_row = st.columns(3)

            second_row[0].metric(
                "Breakout frequency",
                format_percent(profile["breakout_rate"]),
                "Videos at or above 218.8K views",
            )

            second_row[1].metric(
                "Best observed video",
                format_number(profile["best_video_views"]),
                "Highest observed views",
            )

            second_row[2].metric(
                "Observed evidence",
                f"{int(profile['sampled_videos'])} videos",
                "Repeated appearance in export",
            )

            why_surfaced = profile.get("why_surfaced")

            if isinstance(why_surfaced, str) and why_surfaced.strip():
                st.info(why_surfaced)

            next_action = profile.get("next_action")

            if isinstance(next_action, str) and next_action.strip():
                st.success(f"Next action: {next_action}")

            st.caption(
                "Observed performance is not total audience size, future "
                "performance, or partnership fit. Validate follower base, "
                "audience fit, language or geography, and brand safety "
                "outside this application before outreach."
            )


def render_question_and_answer(
    tools: CreatorTools,
    ranked_creators: pd.DataFrame,
) -> None:
    """Render customer-facing Q&A with suggested prompts."""
    with st.container(border=True):
        st.subheader("Evidence based Q&A")

        st.markdown(
            """
Ask a question in plain language about creators or videos in this export.
Answers use the same calculated results shown in the tables above, including
video views, interactions per view, breakout frequency, and repeated video
evidence. The tool clearly explains when the export does not contain enough
information to answer a question.
            """
        )

        comparison_names = ranked_creators["author_name"].head(2).tolist()

        if len(comparison_names) == 2:
            comparison_prompt = (
                f"How do {comparison_names[0]} and {comparison_names[1]} "
                "compare on reach and viewer response?"
            )
        else:
            comparison_prompt = (
                "Compare two ranked creators on reach and viewer response."
            )

        suggested_questions = {
            "Choose a suggested question": "",
            "Which repeat performers have the highest typical reach?": (
                "Which repeat performers have the highest typical reach?"
            ),
            "Which limited-evidence creators should I validate first?": (
                "Which single-video or limited-evidence creators should I "
                "validate first?"
            ),
            "Compare the top two ranked creators": comparison_prompt,
            "Who has the largest audience?": "Who has the largest audience?",
        }

        selected_label = st.selectbox(
            "Suggested questions",
            options=list(suggested_questions),
        )

        suggested_question = suggested_questions[selected_label]

        with st.form("question_form"):
            question = st.text_input(
                "Your question",
                value=suggested_question,
                placeholder=(
                    "Example: Which repeat performers have the highest "
                    "typical reach?"
                ),
            )

            submitted = st.form_submit_button("Review the evidence")

        if submitted:
            with st.spinner("Reviewing the calculated evidence..."):
                response = ask_gemini(question, tools)

            st.session_state.last_qna_response = response
            st.session_state.last_qna_question = question

        response = st.session_state.get("last_qna_response")

        if response:
            if response["status"] == "ok":
                st.markdown(
                    response["answer"],
                    unsafe_allow_html=True,
                )
            else:
                st.warning(response["answer"])


def main() -> None:
    """Run the one-screen Streamlit dashboard."""
    st.set_page_config(
        page_title="Creator Partnership Triage",
        page_icon="📊",
        layout="wide",
    )

    inject_dashboard_styles()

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

    tools = CreatorTools(data)

    ranked_creators = data["ranked_creators"]
    watchlist = data["watchlist"]
    content_context = data["content_context"]

    single_creator_share = (
        data["single_video_creators"] / data["distinct_creators"]
    )

    st.title("Creator Partnership Triage")

    st.caption(
        "A practical review tool for deciding where creator partnership "
        "validation effort should go first."
    )

    st.markdown(
        f"""
**{data["eligible_creator_count"]} of {data["distinct_creators"]} creators**
appeared at least {MIN_POSTS} times in this 91-day trending export. Repeat
appearance is the strongest consistency signal available in this sample.
        """
    )

    metric_columns = st.columns(4)

    metric_columns[0].metric(
        "Repeated-evidence creators",
        data["eligible_creator_count"],
        f"{MIN_POSTS}+ videos in this export",
    )

    metric_columns[1].metric(
        "Creators seen once",
        f"{single_creator_share:.0%}",
        f"{data['single_video_creators']} of {data['distinct_creators']}",
    )

    metric_columns[2].metric(
        "Typical video reach",
        format_number(data["median_views"]),
        "Median views across all videos",
    )

    metric_columns[3].metric(
        "Breakout-video benchmark",
        format_number(data["breakout_view_threshold"]),
        "Top 25% of observed views",
    )

    st.divider()

    render_prioritization_framework(data)

    st.divider()

    st.header("Tier 1: Repeated evidence creator opportunities")

    st.info(
        """
**How to use this table:** Start here when deciding which creators deserve
partnership-validation effort first. Higher opportunity scores combine stronger
typical reach, stronger interactions per view, and more frequent breakout
videos among creators observed at least three times. Use these values to
compare observed evidence, then validate audience fit and brand suitability
outside this tool.
        """
    )

    st.dataframe(
        prepare_ranked_creators_table(ranked_creators),
        width="stretch",
        height=540,
        hide_index=True,
    )

    st.caption(
        "The opportunity score compares creators in the repeated-evidence "
        "group only. It is not a measure of total audience size or "
        "partnership fit."
    )

    render_creator_decision_matrix(ranked_creators)

    render_creator_profile_selector(ranked_creators)

    render_tier_one_definitions()

    st.divider()

    st.header("Tier 2: Validate first individual-video leads")

    st.info(
        """
**How to use this table:** These videos show high observed reach and viewer
response from creators with limited history in this export. Use this list to
decide where to collect more creator history first. A high position signals a
strong individual video, not proof that the creator will perform consistently.
        """
    )

    st.dataframe(
        prepare_watchlist_table(watchlist),
        width="stretch",
        height=410,
        hide_index=True,
    )

    st.caption(
    "Tier 2 ranks individual-video leads. It does not assign a creator "
    "opportunity score to creators with fewer than three sampled videos."
)

    render_tier_two_definitions()

    st.divider()

    st.header("Recurring content context: hypotheses to validate")

    st.info(
        """
These recurring hashtag patterns can inform campaign hypotheses. They are not
content recommendations and do not show that a hashtag caused higher
performance. Use them as starting points for further creative and audience
validation.
        """
    )

    st.dataframe(
        prepare_content_context_table(content_context),
        width="stretch",
        height=280,
        hide_index=True,
    )

    render_content_context_definitions()

    st.divider()

    render_question_and_answer(tools, ranked_creators)

    render_methods_and_limitations()


if __name__ == "__main__":
    main()