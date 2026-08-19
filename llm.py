from __future__ import annotations

import json
import os
from typing import Any

import requests
from dotenv import load_dotenv

from tools import CreatorTools


load_dotenv()


GEMINI_MODEL = "gemini-3.6-flash"

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

REQUEST_TIMEOUT_SECONDS = 30

BLUE = "#1D4ED8"
GREEN = "#15803D"
MUTED = "#475569"


SYSTEM_INSTRUCTION = """
You are the explanation layer for Creator Partnership Triage.

Answer questions about the supplied TikTok trending-video export using only
facts returned by approved local tools. You do not have access to raw CSV rows,
the web, follower counts, demographics, conversion, brand fit, brand safety,
total audience size, future performance, or creator history outside this export.

Use tools when a question can be answered by:
- ranking repeated-evidence creators,
- listing validate-first individual-video leads,
- looking up one creator profile,
- comparing exactly two creators.

Do not call a tool for unsupported questions such as "Who has the largest
audience?" Explain that follower count and total audience size are unavailable.

Never invent numbers, ranks, metrics, creator facts, or caveats. Use only
returned tool results. Always call the metric "interactions per view"; never
call it engagement rate or interaction rate. Do not assign a Tier 1 creator
opportunity score to a creator with fewer than three sampled videos.

After receiving a local tool result, return exactly two Markdown sections:

### Finding
Write one or two concise sentences that directly answer the question.

### Supporting details
Write a concise explanation of the evidence. Do not repeat every metric for
every creator because the application renders a detailed creator-by-creator
evidence list below your explanation.

Do not write Caveats or Next action. The application appends those sections
deterministically from Python-computed tool results.

Use no headings other than Finding and Supporting details. Keep your entire
response under 170 words. Do not add a conclusion after Supporting details.
"""


TOOL_DECLARATIONS = [
    {
        "functionDeclarations": [
            {
                "name": "get_top_creators",
                "description": (
                    "Get Tier 1 repeated-evidence creators or Tier 2 "
                    "individual-video validation-watchlist leads."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "tier": {
                            "type": "STRING",
                            "enum": ["evaluable", "watchlist"],
                            "description": (
                                "'evaluable' is for creators with at least "
                                "three sampled videos. 'watchlist' is for "
                                "creators below that threshold."
                            ),
                        },
                        "metric": {
                            "type": "STRING",
                            "enum": [
                                "creator_opportunity_score",
                                "median_views",
                                "median_interactions_per_view",
                                "breakout_rate",
                            ],
                            "description": (
                                "Required only for Tier 1. Watchlist results "
                                "use their fixed precomputed order."
                            ),
                        },
                        "limit": {
                            "type": "INTEGER",
                            "minimum": 1,
                            "maximum": 10,
                            "description": "Number of results to return.",
                        },
                    },
                    "required": ["tier", "limit"],
                },
            },
            {
                "name": "get_creator_profile",
                "description": (
                    "Get observed performance and evidence status for one "
                    "creator in the supplied export."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "author_name": {
                            "type": "STRING",
                            "description": "Creator handle or name.",
                        },
                    },
                    "required": ["author_name"],
                },
            },
            {
                "name": "compare_creators",
                "description": (
                    "Compare exactly two creators on observed reach, "
                    "interactions per view, breakout rate, and Tier 1 score "
                    "when eligible."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "author_names": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                            "minItems": 2,
                            "maxItems": 2,
                            "description": "Exactly two creator names.",
                        },
                    },
                    "required": ["author_names"],
                },
            },
        ]
    }
]


def _text_part(text: str) -> dict[str, Any]:
    """Build one Gemini text content part."""
    return {"text": text}


def _user_message(question: str) -> dict[str, Any]:
    """Build the initial Gemini question message."""
    return {
        "role": "user",
        "parts": [_text_part(question)],
    }


def _tool_result_message(
    function_name: str,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Return approved local tool output to Gemini."""
    return {
        "role": "user",
        "parts": [
            {
                "functionResponse": {
                    "name": function_name,
                    "response": result,
                }
            }
        ],
    }


def _extract_text(candidate: dict[str, Any]) -> str:
    """Extract all text parts from a Gemini candidate."""
    parts = candidate.get("content", {}).get("parts", [])

    return "\n".join(
        part["text"]
        for part in parts
        if isinstance(part.get("text"), str)
    ).strip()


def _extract_function_call(
    candidate: dict[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    """Extract a Gemini function call, if one exists."""
    parts = candidate.get("content", {}).get("parts", [])

    for part in parts:
        function_call = part.get("functionCall")

        if not function_call:
            continue

        name = function_call.get("name")
        arguments = function_call.get("args", {})

        if isinstance(name, str) and isinstance(arguments, dict):
            return name, arguments

    return None


def _api_error_message(response: requests.Response) -> str:
    """Build a short UI-safe Gemini API error message."""
    try:
        message = response.json().get("error", {}).get("message")

        if message:
            return f"Gemini API error: {message}"
    except ValueError:
        pass

    return (
        "Gemini API returned an error. Check the API key, model access, "
        "and network connection."
    )


def _format_number(value: Any) -> str:
    """Format an observed numeric fact for display."""
    if value is None:
        return "Not available"

    number = float(value)

    if number >= 1_000_000:
        return f"{number / 1_000_000:.1f}M"

    if number >= 1_000:
        return f"{number / 1_000:.1f}K"

    return f"{number:.0f}"


def _format_percent(value: Any) -> str:
    """Format a decimal proportion for display."""
    if value is None:
        return "Not available"

    return f"{float(value):.1%}"


def _safe_text(value: Any, default: str) -> str:
    """Return non-empty text or a safe fallback."""
    if isinstance(value, str) and value.strip():
        return value.strip()

    return default


def _metric(label: str, value: str, color: str = BLUE) -> str:
    """Render one compact, color-coded metric line."""
    return (
        f"<li><span style='color:{MUTED};'>{label}:</span> "
        f"<strong style='color:{color};'>{value}</strong></li>"
    )


def _creator_card(
    creator_name: str,
    metrics: list[str],
    context: str | None = None,
) -> str:
    """Render one readable creator evidence block."""
    context_html = (
        f"<div style='color:{MUTED}; font-size:0.88rem; margin-top:0.15rem;'>"
        f"{context}</div>"
        if context
        else ""
    )

    metric_html = "".join(metrics)

    return (
        "<div style='border-left: 4px solid #2563EB; padding: 0.55rem 0.9rem; "
        "margin: 0.65rem 0 0.9rem 0; background: #F8FAFC; border-radius: "
        "0 0.4rem 0.4rem 0;'>"
        f"<div style='font-weight:700; color:#0F172A;'>@{creator_name}</div>"
        f"{context_html}"
        "<ul style='margin:0.35rem 0 0.1rem 1.1rem; padding:0;'>"
        f"{metric_html}"
        "</ul>"
        "</div>"
    )


def _caveat_lines(caveats: list[Any]) -> list[str]:
    """Render up to two Python-computed caveat bullets."""
    clean_caveats = []

    for caveat in caveats:
        text = _safe_text(caveat, "")

        if text:
            clean_caveats.append(text)

    if not clean_caveats:
        clean_caveats = [
            (
                "Observed results reflect supplied trending-video records, "
                "not total audience size or partnership fit."
            )
        ]

    return [
        f"- {caveat}"
        for caveat in clean_caveats[:2]
    ]


def _default_next_action(
    function_name: str,
    rows: list[dict[str, Any]],
) -> str:
    """Choose a permitted deterministic next action."""
    if function_name == "get_top_creators":
        if rows and "video_opportunity_score" in rows[0]:
            return (
                "Collect more videos for the named creators before treating "
                "their observed video performance as consistent."
            )

        return (
            "Compare two named creators using the comparison flow, then "
            "validate follower base, audience fit, language or geography, "
            "and brand safety outside this application before outreach."
        )

    if function_name == "get_creator_profile":
        if rows and int(rows[0].get("sampled_videos") or 0) < 3:
            return (
                "Collect more videos for this creator before deciding whether "
                "observed performance is consistent."
            )

        return (
            "Compare this creator with another ranked creator, then validate "
            "audience fit and brand suitability outside this application "
            "before outreach."
        )

    return (
        "Validate follower base, audience fit, language or geography, and "
        "brand safety outside this application before outreach."
    )


def _render_top_creator_cards(
    rows: list[dict[str, Any]],
    tier: str,
) -> list[str]:
    """Render readable creator cards for ranked or watchlist results."""
    cards: list[str] = []

    if tier == "watchlist":
        for row in rows[:5]:
            author = _safe_text(row.get("author_name"), "Unknown creator")
            sampled_videos = int(row.get("sampled_videos") or 0)

            cards.append(
                _creator_card(
                    creator_name=author,
                    context=(
                        "Individual-video validation lead; creator history "
                        "in this export is limited."
                    ),
                    metrics=[
                        _metric(
                            "Observed views",
                            _format_number(row.get("views")),
                            BLUE,
                        ),
                        _metric(
                            "Interactions per view",
                            _format_percent(
                                row.get("interactions_per_view")
                            ),
                            GREEN,
                        ),
                        _metric(
                            "Video lead score",
                            _format_percent(
                                row.get("video_opportunity_score")
                            ),
                            BLUE,
                        ),
                        _metric(
                            "Evidence",
                            (
                                f"{sampled_videos} sampled video"
                                f"{'s' if sampled_videos != 1 else ''}"
                            ),
                            GREEN,
                        ),
                        _metric(
                            "Primary hashtag",
                            _safe_text(
                                row.get("primary_hashtag"),
                                "No primary hashtag",
                            ),
                            MUTED,
                        ),
                    ],
                )
            )

        return cards

    for row in rows[:5]:
        author = _safe_text(row.get("author_name"), "Unknown creator")
        sampled_videos = int(row.get("sampled_videos") or 0)

        cards.append(
            _creator_card(
                creator_name=author,
                context=(
                    "Repeated-evidence creator in the Tier 1 comparison pool."
                ),
                metrics=[
                    _metric(
                        "Typical reach",
                        _format_number(row.get("median_views")) + " median views",
                        BLUE,
                    ),
                    _metric(
                        "Viewer response",
                        _format_percent(
                            row.get("median_interactions_per_view")
                        )
                        + " interactions per view",
                        GREEN,
                    ),
                    _metric(
                        "Breakout frequency",
                        _format_percent(row.get("breakout_rate")),
                        GREEN,
                    ),
                    _metric(
                        "Opportunity score",
                        _format_percent(
                            row.get("creator_opportunity_score")
                        ),
                        BLUE,
                    ),
                    _metric(
                        "Observed evidence",
                        (
                            f"{sampled_videos} sampled videos; best video "
                            f"{_format_number(row.get('best_video_views'))} "
                            "views"
                        ),
                        MUTED,
                    ),
                ],
            )
        )

    return cards


def _render_profile_cards(
    rows: list[dict[str, Any]],
) -> list[str]:
    """Render one readable creator profile card."""
    if not rows:
        return [
            (
                "<p>No matching creator profile was returned from the supplied "
                "export.</p>"
            )
        ]

    row = rows[0]
    author = _safe_text(row.get("author_name"), "Unknown creator")
    sampled_videos = int(row.get("sampled_videos") or 0)

    metrics = [
        _metric(
            "Typical reach",
            _format_number(row.get("median_views")) + " median views",
            BLUE,
        ),
        _metric(
            "Viewer response",
            _format_percent(row.get("median_interactions_per_view"))
            + " interactions per view",
            GREEN,
        ),
        _metric(
            "Breakout frequency",
            _format_percent(row.get("breakout_rate")),
            GREEN,
        ),
        _metric(
            "Best observed video",
            _format_number(row.get("best_video_views")) + " views",
            BLUE,
        ),
        _metric(
            "Observed evidence",
            f"{sampled_videos} sampled videos",
            MUTED,
        ),
    ]

    if row.get("creator_opportunity_score") is not None:
        metrics.insert(
            3,
            _metric(
                "Opportunity score",
                _format_percent(row.get("creator_opportunity_score")),
                BLUE,
            ),
        )

    return [
        _creator_card(
            creator_name=author,
            context=_safe_text(
                row.get("evidence_label"),
                "Evidence status unavailable.",
            ),
            metrics=metrics,
        )
    ]


def _render_comparison_cards(
    rows: list[dict[str, Any]],
) -> list[str]:
    """Render two readable creator cards for a comparison."""
    cards: list[str] = []

    for row in rows[:2]:
        author = _safe_text(row.get("author_name"), "Unknown creator")
        sampled_videos = int(row.get("sampled_videos") or 0)

        score = row.get("creator_opportunity_score")

        score_display = (
            _format_percent(score)
            if score is not None
            else "Not available below 3 sampled videos"
        )

        cards.append(
            _creator_card(
                creator_name=author,
                context="Observed comparison profile from this export.",
                metrics=[
                    _metric(
                        "Typical reach",
                        _format_number(row.get("median_views"))
                        + " median views",
                        BLUE,
                    ),
                    _metric(
                        "Viewer response",
                        _format_percent(
                            row.get("median_interactions_per_view")
                        )
                        + " interactions per view",
                        GREEN,
                    ),
                    _metric(
                        "Breakout frequency",
                        _format_percent(row.get("breakout_rate")),
                        GREEN,
                    ),
                    _metric(
                        "Opportunity score",
                        score_display,
                        BLUE,
                    ),
                    _metric(
                        "Observed evidence",
                        (
                            f"{sampled_videos} sampled videos; best video "
                            f"{_format_number(row.get('best_video_views'))} "
                            "views"
                        ),
                        MUTED,
                    ),
                ],
            )
        )

    if not cards:
        return [
            (
                "<p>The requested comparison did not return two creator "
                "profiles.</p>"
            )
        ]

    return cards


def _deterministic_finding(
    function_name: str,
    arguments: dict[str, Any],
    rows: list[dict[str, Any]],
) -> str:
    """Create a safe fallback Finding from local facts."""
    if not rows:
        return (
            "The requested evidence could not be found in the supplied "
            "trending-video export."
        )

    if function_name == "get_top_creators":
        if arguments.get("tier") == "watchlist":
            return (
                "These are high-priority individual-video leads to validate "
                "first; they are not a ranking of creator consistency."
            )

        metric = arguments.get("metric")

        if metric == "median_views":
            return (
                "These repeated-evidence creators have the highest typical "
                "reach in the supplied export, based on median views."
            )

        if metric == "median_interactions_per_view":
            return (
                "These repeated-evidence creators have the strongest typical "
                "viewer response in the supplied export, based on median "
                "interactions per view."
            )

        if metric == "breakout_rate":
            return (
                "These repeated-evidence creators most frequently produced "
                "breakout videos in the supplied export."
            )

        return (
            "These are the highest-priority repeated-evidence creator "
            "opportunities under the fixed observed-performance score."
        )

    if function_name == "get_creator_profile":
        author = _safe_text(rows[0].get("author_name"), "This creator")
        count = int(rows[0].get("sampled_videos") or 0)

        if count < 3:
            return (
                f"{author} is a validation lead because the export contains "
                f"only {count} sampled video{'s' if count != 1 else ''}."
            )

        return (
            f"{author} has repeated-observation evidence in this export, "
            f"based on {count} sampled videos."
        )

    if function_name == "compare_creators" and len(rows) == 2:
        first, second = rows

        first_name = _safe_text(first.get("author_name"), "First creator")
        second_name = _safe_text(second.get("author_name"), "Second creator")

        first_views = float(first.get("median_views") or 0)
        second_views = float(second.get("median_views") or 0)

        first_response = float(
            first.get("median_interactions_per_view") or 0
        )
        second_response = float(
            second.get("median_interactions_per_view") or 0
        )

        reach_leader = (
            first_name
            if first_views >= second_views
            else second_name
        )

        response_leader = (
            first_name
            if first_response >= second_response
            else second_name
        )

        if reach_leader == response_leader:
            return (
                f"{reach_leader} leads this comparison on both typical "
                "reach and interactions per view."
            )

        return (
            f"{reach_leader} has stronger typical reach, while "
            f"{response_leader} has stronger interactions per view."
        )

    return (
        "The returned result summarizes observed performance in the supplied "
        "trending-video export."
    )


def _sanitize_llm_text(llm_text: str) -> str:
    """
    Keep only Gemini's Finding and Supporting details sections.

    Creator cards, Caveats, and Next action are rendered by Python.
    """
    text = llm_text.strip()

    if "### Caveats" in text:
        text = text.split("### Caveats", maxsplit=1)[0].rstrip()

    if "### Next action" in text:
        text = text.split("### Next action", maxsplit=1)[0].rstrip()

    if "### Finding" not in text:
        return ""

    if "### Supporting details" in text:
        text = text.split("### Supporting details", maxsplit=1)[0].rstrip()

    return text


def _append_deterministic_sections(
    llm_text: str,
    function_name: str,
    arguments: dict[str, Any],
    tool_result: dict[str, Any],
) -> str:
    """
    Preserve Gemini's short Finding, then render detailed evidence cards.

    HTML is deliberately used for the cards because standard Markdown cannot
    reliably color the individual numeric facts in Streamlit.
    """
    rows = tool_result.get("results", [])
    caveats = tool_result.get("caveats", [])
    text = _sanitize_llm_text(llm_text)

    if not text:
        text = "\n".join(
            [
                "### Finding",
                _deterministic_finding(
                    function_name=function_name,
                    arguments=arguments,
                    rows=rows,
                ),
            ]
        )

    if function_name == "get_top_creators":
        cards = _render_top_creator_cards(
            rows=rows,
            tier=str(arguments.get("tier", "")),
        )
    elif function_name == "get_creator_profile":
        cards = _render_profile_cards(rows)
    else:
        cards = _render_comparison_cards(rows)

    next_action = _default_next_action(
        function_name=function_name,
        rows=rows,
    )

    return "\n".join(
        [
            text.rstrip(),
            "",
            "### Supporting details",
            *cards,
            "",
            "### Caveats",
            *_caveat_lines(caveats),
            "",
            "### Next action",
            f"- {next_action}",
        ]
    )


def _unsupported_answer() -> str:
    """Build a complete response for unsupported questions."""
    return "\n".join(
        [
            "### Finding",
            (
                "This export cannot answer that question because it does not "
                "include the required information."
            ),
            "",
            "### Supporting details",
            (
                "- Available evidence is limited to observed video "
                "performance: views, likes, comments, shares, interactions "
                "per view, and repeated appearance in this export."
            ),
            "",
            "### Caveats",
            (
                "- Follower counts, total audience size, demographics, "
                "conversion, brand fit, brand safety, and future performance "
                "are unavailable."
            ),
            "",
            "### Next action",
            (
                "- Validate follower base, audience fit, language or "
                "geography, and brand safety outside this application before "
                "outreach."
            ),
        ]
    )


def _render_deterministic_answer(
    function_name: str,
    arguments: dict[str, Any],
    tool_result: dict[str, Any],
) -> str:
    """Build a full answer if Gemini fails after a valid local tool query."""
    rows = tool_result.get("results", [])

    finding = _deterministic_finding(
        function_name=function_name,
        arguments=arguments,
        rows=rows,
    )

    return _append_deterministic_sections(
        llm_text=f"### Finding\n{finding}",
        function_name=function_name,
        arguments=arguments,
        tool_result=tool_result,
    )


def _validate_and_run_tool(
    tools: CreatorTools,
    tool_name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """Validate Gemini arguments before executing approved read-only tools."""
    if tool_name == "get_top_creators":
        tier = arguments.get("tier")
        metric = arguments.get("metric")
        limit = arguments.get("limit")

        if not isinstance(tier, str):
            return {
                "results": [],
                "caveats": ["Tool error: tier must be a string."],
                "metadata": {},
            }

        if not isinstance(limit, int):
            return {
                "results": [],
                "caveats": ["Tool error: limit must be an integer."],
                "metadata": {},
            }

        if metric is not None and not isinstance(metric, str):
            return {
                "results": [],
                "caveats": ["Tool error: metric must be a string."],
                "metadata": {},
            }

        return tools.get_top_creators(
            tier=tier,
            metric=metric,
            limit=limit,
        )

    if tool_name == "get_creator_profile":
        author_name = arguments.get("author_name")

        if not isinstance(author_name, str):
            return {
                "results": [],
                "caveats": [
                    "Tool error: author_name must be a string."
                ],
                "metadata": {},
            }

        return tools.get_creator_profile(
            author_name=author_name,
        )

    if tool_name == "compare_creators":
        author_names = arguments.get("author_names")

        if (
            not isinstance(author_names, list)
            or not all(isinstance(name, str) for name in author_names)
        ):
            return {
                "results": [],
                "caveats": [
                    "Tool error: author_names must be a list of strings."
                ],
                "metadata": {},
            }

        return tools.compare_creators(
            author_names=author_names,
        )

    return {
        "results": [],
        "caveats": [
            f"Tool error: '{tool_name}' is not an approved tool."
        ],
        "metadata": {},
    }


def _fallback_for_known_question(
    question: str,
    tools: CreatorTools,
) -> dict[str, str] | None:
    """
    Answer known prompts only when Gemini is unavailable.

    This is never used before the normal Gemini request.
    """
    normalized = " ".join(question.casefold().split())

    if (
        "highest typical reach" in normalized
        or "repeat performers" in normalized
    ):
        arguments = {
            "tier": "evaluable",
            "metric": "median_views",
            "limit": 5,
        }

        result = tools.get_top_creators(**arguments)

        return {
            "status": "ok",
            "answer": _render_deterministic_answer(
                function_name="get_top_creators",
                arguments=arguments,
                tool_result=result,
            ),
        }

    if (
        "limited-evidence" in normalized
        or "single-video" in normalized
        or "validate first" in normalized
    ):
        arguments = {
            "tier": "watchlist",
            "limit": 5,
        }

        result = tools.get_top_creators(**arguments)

        return {
            "status": "ok",
            "answer": _render_deterministic_answer(
                function_name="get_top_creators",
                arguments=arguments,
                tool_result=result,
            ),
        }

    if (
        "largest audience" in normalized
        or "total audience" in normalized
        or "follower count" in normalized
    ):
        return {
            "status": "ok",
            "answer": _unsupported_answer(),
        }

    return None


def _error_or_fallback(
    question: str,
    tools: CreatorTools,
    error_message: str,
) -> dict[str, str]:
    """Use deterministic output only after Gemini/network failure."""
    fallback = _fallback_for_known_question(question, tools)

    if fallback:
        return fallback

    return {
        "status": "error",
        "answer": error_message,
    }


def ask_gemini(
    question: str,
    tools: CreatorTools,
) -> dict[str, str]:
    """
    Run Gemini function calling over approved local tools.

    Gemini routes the question and provides a concise Finding. Python owns the
    creator-card evidence layout, caveats, next action, and reliability paths.
    """
    question = question.strip()

    if not question:
        return {
            "status": "error",
            "answer": "Enter a question before submitting.",
        }

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return _error_or_fallback(
            question=question,
            tools=tools,
            error_message=(
                "The Q&A service is not configured. Add GEMINI_API_KEY to "
                ".env to use Gemini-powered Q&A."
            ),
        )

    contents: list[dict[str, Any]] = [_user_message(question)]

    last_function_name = ""
    last_arguments: dict[str, Any] = {}
    last_tool_result: dict[str, Any] = {
        "results": [],
        "caveats": [],
        "metadata": {},
    }

    for _ in range(2):
        payload = {
            "systemInstruction": {
                "parts": [_text_part(SYSTEM_INSTRUCTION)]
            },
            "contents": contents,
            "tools": TOOL_DECLARATIONS,
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 500,
            },
        }

        try:
            response = requests.post(
                GEMINI_URL,
                params={"key": api_key},
                json=payload,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except requests.RequestException:
            return _error_or_fallback(
                question=question,
                tools=tools,
                error_message=(
                    "The Q&A service did not respond in time. Please try "
                    "again. Dashboard tables remain available because they "
                    "are calculated locally from the supplied export."
                ),
            )

        if not response.ok:
            return _error_or_fallback(
                question=question,
                tools=tools,
                error_message=_api_error_message(response),
            )

        try:
            response_data = response.json()
        except ValueError:
            return _error_or_fallback(
                question=question,
                tools=tools,
                error_message=(
                    "The Q&A service returned an unreadable response. "
                    "Please try again."
                ),
            )

        candidates = response_data.get("candidates", [])

        if not candidates:
            return _error_or_fallback(
                question=question,
                tools=tools,
                error_message=(
                    "The Q&A service returned no answer. Please ask a more "
                    "specific question about a creator or video."
                ),
            )

        candidate = candidates[0]
        function_call = _extract_function_call(candidate)

        if function_call is None:
            llm_text = _extract_text(candidate)

            if last_function_name:
                if llm_text:
                    return {
                        "status": "ok",
                        "answer": _append_deterministic_sections(
                            llm_text=llm_text,
                            function_name=last_function_name,
                            arguments=last_arguments,
                            tool_result=last_tool_result,
                        ),
                    }

                return {
                    "status": "ok",
                    "answer": _render_deterministic_answer(
                        function_name=last_function_name,
                        arguments=last_arguments,
                        tool_result=last_tool_result,
                    ),
                }

            return {
                "status": "ok",
                "answer": _unsupported_answer(),
            }

        function_name, arguments = function_call

        tool_result = _validate_and_run_tool(
            tools=tools,
            tool_name=function_name,
            arguments=arguments,
        )

        last_function_name = function_name
        last_arguments = arguments
        last_tool_result = tool_result

        contents.append(candidate["content"])
        contents.append(
            _tool_result_message(
                function_name=function_name,
                result=json.loads(json.dumps(tool_result)),
            )
        )

    if last_function_name:
        return {
            "status": "ok",
            "answer": _render_deterministic_answer(
                function_name=last_function_name,
                arguments=last_arguments,
                tool_result=last_tool_result,
            ),
        }

    return _error_or_fallback(
        question=question,
        tools=tools,
        error_message=(
            "The Q&A service did not finish a routed question. Please try "
            "again."
        ),
    )