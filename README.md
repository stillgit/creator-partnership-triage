# Creator Partnership Triage

A local Streamlit decision-support prototype for reviewing a supplied export of trending TikTok videos.

The app helps a creator-partnerships lead decide where to spend partnership-validation effort first. It separates creators with repeated observed evidence from high-upside individual-video leads that need more validation before outreach.

This is an evidence-aware outreach-triage tool. It is **not** a forecasting model, universal creator ranking, audience-sizing tool, or partnership-fit assessment.

---

## What it does

The dashboard provides:

- A headline summary of the supplied 1,000-video trending export.
- Tier 1 ranking for creators with repeated appearance in the export.
- Tier 2 watchlist for strong individual-video leads from creators with limited observed history.
- Recurring hashtag context for campaign hypotheses.
- Plain-language Q&A: Gemini interprets the question, while the app answers using locally calculated creator and video evidence.
- Deterministic caveats and next actions based on local evidence.
- A Tier 1 decision matrix for understanding reach-versus-viewer-response tradeoffs.
- A searchable Tier 1 creator profile panel.

---

## Decision approach

The supplied export contains:

- 1,000 trending TikTok videos.
- 802 distinct creators.
- 29 creators with at least 3 sampled videos.
- 711 creators with exactly 1 sampled video.
- A median video-view count of 82.5K.
- A breakout-video threshold of 218.8K observed views.

The app uses a fixed threshold of **3 sampled videos** to distinguish repeated-evidence creators from limited-evidence validation leads.

### Tier 1: Repeated evidence creator opportunities

Creators with at least 3 sampled videos are compared using:

| Component | Weight | Metric |
|---|---:|---|
| Typical reach | 40% | Median views |
| Typical viewer response | 40% | Median interactions per view |
| Breakout frequency | 20% | Share of sampled videos at or above 218.8K views |

The Tier 1 opportunity score is a relative prioritization score within the repeated-evidence creator pool. It is not a probability of partnership success.

### Tier 2: Validate-first individual-video leads

Creators with fewer than 3 sampled videos are not assigned a Tier 1 creator opportunity score.

Instead, the app surfaces individual videos using a fixed video lead score:

| Component | Weight | Metric |
|---|---:|---|
| Observed reach | 60% | Views percentile across all supplied videos |
| Viewer response | 40% | Interactions-per-view percentile across all supplied videos |

Tier 2 results are validation leads, not evidence that a creator performs consistently.

### Interactions per view

```text
interactions per view =
(likes + comments + shares) / views
```

This metric reflects recorded viewer actions conditional on the observed views a video received. It is not follower-based engagement because follower counts are unavailable.

---

## Dashboard sections

### Tier 1 ranking

The Tier 1 table shows:

- Creator.
- Sampled videos.
- Opportunity score.
- Median views.
- Interactions per view.
- Breakout rate.
- Best observed video views.

Creators need at least 3 sampled videos to appear in this ranking.

### Where should we validate next?

This optional decision matrix helps explain why two Tier 1 creators may be worth validating for different reasons.

- Move **right** for stronger typical reach, measured by median views.
- Move **up** for stronger viewer response, measured by interactions per view.
- Larger circles represent more sampled videos in the export.
- Dashed lines show the middle Tier 1 values and are visual reference points only.

| Color | Interpretation |
|---|---|
| Green | Prioritize validation: higher typical reach and stronger viewer response |
| Blue | Reach-led candidates: stronger reach than viewer response |
| Purple | Response-led candidates: stronger viewer response than reach |
| Gray | Lower observed priority relative to Tier 1 creators |

The matrix compares only Tier 1 creators with repeated evidence. It does not estimate total audience size, forecast future performance, or determine partnership fit.

### Review a Tier 1 creator profile

The searchable creator-profile panel lets users inspect one Tier 1 creator’s:

- Median views.
- Interactions per view.
- Opportunity score.
- Breakout rate.
- Best observed video.
- Sampled-video count.
- Verified status, when available.
- Deterministic reason surfaced and next action.

Click the selector and begin typing a creator handle to filter the list.

### Tier 2 watchlist

The Tier 2 table shows:

- Creator.
- Number of creator videos in the export.
- Views for the highlighted video.
- Interactions per view.
- Primary hashtag.
- Video lead score.

A Tier 2 creator may be a valuable future lead, but the available export does not provide enough repeated evidence to claim consistency.

### Recurring content context

The content-context table lists recurring primary hashtags with:

- Sampled videos.
- Distinct creators.
- Median views.
- Median interactions per view.
- Example caption.

These are hypotheses for campaign exploration. They do not prove that a hashtag caused performance and are not content recommendations.

### Evidence-based Q&A

The Q&A workflow uses Gemini to understand the user’s question and select a safe local data lookup. The app then returns answers from precomputed creator and video evidence; Gemini does not receive the raw CSV or calculate rankings.

The application limits Gemini to approved, read-only lookups for:

- Repeated-evidence creator rankings.
- Limited-evidence video watchlist leads.
- Individual creator profiles.
- Comparisons between exactly two creators.

Python owns all numerical calculations, score definitions, caveats, and next actions.

Supported Q&A paths include:

- Which repeat performers have the highest typical reach?
- Which single-video or limited-evidence creators should I validate first?
- How do two creators compare on reach and viewer response?
- Who has the largest audience?

The final prompt is intentionally unsupported because follower counts and total audience size are not available in the supplied export.

---

## Architecture

```text
2026datathon_interview_data.csv
            |
            v
       analysis.py
            |
            v
        tools.py
            |
            v
         llm.py
            |
            v
         app.py
```

### Module responsibilities

| Module | Responsibility |
|---|---|
| `analysis.py` | Loads, cleans, aggregates, and scores the supplied CSV using pandas |
| `tools.py` | Provides validated, read-only queries over precomputed analytical tables |
| `llm.py` | Uses Gemini to interpret questions and route them to approved local data lookups |
| `app.py` | Renders the one-screen Streamlit dashboard and interactions |

### Design boundaries

- `analysis.py` does not import Streamlit or call Gemini.
- `tools.py` does not read the raw CSV.
- `llm.py` does not calculate metrics or rankings.
- `app.py` orchestrates display and user interaction.
- Gemini does not receive raw CSV rows.
- Gemini does not calculate scores, rankings, caveats, or next actions.

---

## Project structure

```text
creator-insights/
├── 2026datathon_interview_data.csv
├── analysis.py
├── tools.py
├── llm.py
├── app.py
├── requirements.txt
├── README.md
├── .env.example
└── .gitignore
```

---

## Installation

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create your environment file:

```bash
cp .env.example .env
```

Add your Gemini API key to `.env`:

```text
GEMINI_API_KEY=your_api_key_here
```

Run the dashboard:

```bash
streamlit run app.py
```

---

## Dependencies

```text
pandas
streamlit
python-dotenv
requests
plotly>=5.24,<6
```

---

## Data limitations

This application ranks observed performance within a supplied 1,000-video trending export.

It cannot estimate:

- Follower base.
- Total audience reach.
- Follower growth.
- True follower-based engagement.
- Audience demographics.
- Audience geography or language.
- Conversion.
- Brand fit.
- Brand safety.
- Future performance.
- Causal impact of hashtags, captions, music, or other video attributes.

The export’s sampling method is unknown. Because it contains trending videos, it may overrepresent high-performing content. Results should be validated before outreach.

Repeated appearance is stronger observed evidence than a single appearance in this export, but it is not free from selection bias and does not establish partnership suitability.

---

## Recommended validation workflow

1. Review Tier 1 creators with repeated observed evidence.
2. Use the decision matrix to understand whether a creator is reach-led, response-led, or strong on both dimensions.
3. Inspect the creator profile for sampled-video evidence and observed performance context.
4. Compare close candidates using the Q&A comparison workflow.
5. Use Tier 2 to identify strong individual-video leads that need more creator-history research.
6. Validate follower base, audience fit, language or geography, and brand safety outside this application before outreach.

---

## Notes for review

The prototype intentionally avoids:

- Forecasting or machine-learning claims.
- Trend or growth claims.
- Content recommendation claims.
- Sentiment analysis or caption mining.
- Music or duration recommendations.
- Web search, RAG, or external creator enrichment.
- Multiple pages or deployment infrastructure.

The product prioritizes transparent observed evidence and clear next steps over unsupported certainty.