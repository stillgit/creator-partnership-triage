from __future__ import annotations

import json
import os
from typing import Any

import requests
from dotenv import load_dotenv

from tools import CreatorTools


# Load GEMINI_API_KEY from the project's .env file.
load_dotenv()


# Gemini model used for function calling.
# You can change this later if your account uses a different supported model.
GEMINI_MODEL = "gemini-3.6-flash"

# Gemini REST endpoint. The API key is sent as a query parameter.
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

# Keep requests bounded so a temporary API/network issue does not freeze the UI.
REQUEST_TIMEOUT_SECONDS = 30


SYSTEM_INSTRUCTION = """
You are the explanation layer for Creator Partnership Triage.

Your job is to answer questions about the supplied TikTok trending-video export
using only facts returned by the approved local tools. You do not have access
to raw CSV rows, the web, follower counts, demographics, conversion, brand
fit, brand safety, total audience size, future performance, or creator history
outside this export.

Use tools when a question can be answered by:
- ranking repeated-evidence creators,
- listing validate-first video leads,
- looking up one creator profile,
- comparing exactly two creators.

Do not call a tool for unsupported questions, such as "Who has the largest
audience?" Explain that follower count and total audience size are unavailable.

Never invent numbers, ranks, metrics, creator facts, or caveats. Use only
returned tool results. Always call the metric "interactions per view"; never
call it engagement rate or interaction rate. Do not call a Tier 1 creator
opportunity score for a creator with fewer than three sampled videos.

Use this answer structure when results are available:
1. Finding
2. Evidence
3. Caveats
4. Next action

Allowed next actions:
- Collect more videos for a named creator before deciding.
- Compare two named creators using the comparison flow.
- Confirm the definition/weights for promising with the stakeholder.
- Validate follower base, audience fit, language/geography, and brand safety
  outside this dataset before outreach.

Make clear that external validation is outside this application.
"""


# Gemini function declarations. These exactly mirror the approved methods
# on CreatorTools and prevent arbitrary raw-data requests.
TOOL_DECLARATIONS = [
    {
        "functionDeclarations": [
            {
                "name": "get_top_creators",
                "description": (
                    "Get either Tier 1 repeated-evidence creators or the "
                    "Tier 2 precomputed individual-video validation watchlist."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "tier": {
                            "type": "STRING",
                            "enum": ["evaluable", "watchlist"],
                            "description": (
                                "'evaluable' means creators with at least "
                                "three sampled videos. 'watchlist' means "
                                "creators below the three-video threshold."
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
                                "Required only for evaluable Tier 1 results. "
                                "Watchlist uses its fixed precomputed order."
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
                            "description": "Creator handle or creator name.",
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
                            "description": (
                                "Exactly two creator handles or names."
                            ),
                        },
                    },
                    "required": ["author_names"],
                },
            },
        ]
    }
]


def _text_part(text: str) -> dict[str, Any]:
    """Create a Gemini text message part."""
    return {"text": text}


def _user_message(question: str) -> dict[str, Any]:
    """Create the initial user question message for Gemini."""
    return {
        "role": "user",
        "parts": [_text_part(question)],
    }


def _tool_result_message(
    function_name: str,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Return local tool output to Gemini as a function response."""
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
    """Extract text parts from one Gemini response candidate."""
    parts = candidate.get("content", {}).get("parts", [])

    text_parts = [
        part["text"]
        for part in parts
        if "text" in part and isinstance(part["text"], str)
    ]

    return "\n".join(text_parts).strip()


def _extract_function_call(
    candidate: dict[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    """Extract one Gemini function call, if the model returned one."""
    parts = candidate.get("content", {}).get("parts", [])

    for part in parts:
        function_call = part.get("functionCall")

        if function_call:
            name = function_call.get("name")
            arguments = function_call.get("args", {})

            if isinstance(name, str) and isinstance(arguments, dict):
                return name, arguments

    return None


def _api_error_message(response: requests.Response) -> str:
    """Build a short UI-safe message from a Gemini API error response."""
    try:
        payload = response.json()
        error_message = payload.get("error", {}).get("message")

        if error_message:
            return f"Gemini API error: {error_message}"
    except ValueError:
        pass

    return (
        "Gemini API returned an error. Check the API key, model access, "
        "and network connection."
    )


def _validate_and_run_tool(
    tools: CreatorTools,
    tool_name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """
    Validate Gemini-selected tool calls before executing local tool methods.

    Invalid calls return structured errors back to Gemini instead of
    crashing the Streamlit application.
    """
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

        return tools.get_creator_profile(author_name=author_name)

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

        return tools.compare_creators(author_names=author_names)

    return {
        "results": [],
        "caveats": [f"Tool error: '{tool_name}' is not approved."],
        "metadata": {},
    }


def ask_gemini(
    question: str,
    tools: CreatorTools,
) -> dict[str, str]:
    """
    Ask Gemini a bounded product question using approved local tool calls.

    Returns a UI-safe dictionary with:
    - status: "ok" or "error"
    - answer: plain-English explanation or readable guidance
    """
    question = question.strip()

    if not question:
        return {
            "status": "error",
            "answer": "Enter a question before submitting.",
        }

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return {
            "status": "error",
            "answer": (
                "Gemini Q&A is unavailable because GEMINI_API_KEY is not "
                "configured. The dashboard data tables are still available."
            ),
        }

    # Begin a short function-calling conversation with the user's question.
    contents: list[dict[str, Any]] = [_user_message(question)]

    # At most two API rounds: the model can request a local tool once,
    # then receives the result and writes its grounded explanation.
    for _ in range(2):
        payload = {
            "systemInstruction": {
                "parts": [_text_part(SYSTEM_INSTRUCTION)]
            },
            "contents": contents,
            "tools": TOOL_DECLARATIONS,
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 1200,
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
            return {
                "status": "error",
                "answer": (
                    "Gemini did not respond in time. Please try again. "
                    "The dashboard tables remain available because they are "
                    "computed locally from the supplied export."
                ),
            }

        if not response.ok:
            return {
                "status": "error",
                "answer": _api_error_message(response),
            }

        try:
            response_data = response.json()
        except ValueError:
            return {
                "status": "error",
                "answer": (
                    "Gemini returned an unreadable response. Please try again."
                ),
            }

        candidates = response_data.get("candidates", [])

        if not candidates:
            return {
                "status": "error",
                "answer": (
                    "Gemini returned no answer. Please try a more specific "
                    "question."
                ),
            }

        candidate = candidates[0]

        # If Gemini answered directly, it should be an unsupported-question
        # response or a direct clarification, so return its text as-is.
        function_call = _extract_function_call(candidate)

        if function_call is None:
            text = _extract_text(candidate)

            if text:
                return {
                    "status": "ok",
                    "answer": text,
                }

            return {
                "status": "error",
                "answer": (
                    "Gemini returned no text or approved tool call. "
                    "Please try again."
                ),
            }

        # Execute only an approved, validated local tool call.
        function_name, arguments = function_call

        tool_result = _validate_and_run_tool(
            tools=tools,
            tool_name=function_name,
            arguments=arguments,
        )

        # Add the model function-call message and the local tool response.
        # Gemini needs both to continue the function-calling conversation.
        contents.append(candidate["content"])
        contents.append(
            _tool_result_message(
                function_name=function_name,
                result=json.loads(json.dumps(tool_result)),
            )
        )

    return {
        "status": "error",
        "answer": (
            "Gemini did not finish a grounded response after the tool call. "
            "Please try again."
        ),
    }