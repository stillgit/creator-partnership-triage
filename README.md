# Creator Partnership Triage

A local, one-screen decision-support prototype for a Head of Creator Partnerships reviewing a supplied export of trending TikTok videos.

The application is an evidence-aware outreach-triage tool. It separates creators with repeated observed performance in the export from high-upside individual-video leads that need validation before outreach.

It is **not** a forecasting model, universal creator ranking, or complete partnership-fit assessment.

## Run locally

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a local environment file:

```bash
cp .env.example .env
```

Add your Gemini API key to `.env`:

```text
GEMINI_API_KEY=your_key_here
```

Start the Streamlit app:

```bash
streamlit run app.py
```

The dashboard works without a Gemini API key. Only the Q&A section requires Gemini; if the key is missing, unavailable, or rate-limited, the local dashboard tables continue to work.

## Project structure

```text
creator-insights/
├── 2026datathon_interview_data.csv  # Supplied source export
├── data_understanding.py            # Reproducible exploratory data audit
├── analysis.py                      # Deterministic cleaning, aggregation, and scoring
├── tools.py                         # Approved read-only local data queries
├── llm.py                           # Gemini REST function-calling explanation layer
├── app.py                           # One-screen Streamlit interface
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Decision approach

The supplied export contains 1,000 trending video records from 802 creators over a 91-day window.

Creator-level evidence is sparse:

- 711 of 802 creators appear once.
- 91 creators appear at least twice.
- 29 creators appear at least three times.

The application uses two evidence tiers.

### Tier 1: Ranked creator opportunities

Creators with at least 3 sampled videos are comparatively ranked.

Repeat appearance is the strongest consistency signal available in this export. It is not proof of total audience size, partnership fit, or future performance.

### Tier 2: Validate-first watchlist

Creators with fewer than 3 sampled videos are shown as individual-video validation leads.

A high-performing video can indicate upside, but it does not establish consistent creator performance. Tier 2 creators do not receive the Tier 1 creator opportunity score.

## Definition of promising

A promising opportunity has:

- Strong observed reach.
- Strong viewer response conditional on observed views.
- Repeated appearance across several sampled videos when available.

Partnership fit requires external validation beyond this dataset.

## Metrics

### Interactions per view

```text
interactions = likes + comments + shares
interactions_per_view = interactions / views
```

The application uses the precise term **interactions per view** rather than engagement rate because follower counts are unavailable.

### Breakout video

A video is classified as a breakout when it reaches at least 218,800 views.

```text
breakout_video = views >= 218,800
```

The threshold is the 75th percentile of views across the full supplied export.

```text
breakout_rate = breakout videos / sampled videos for one creator
```

## Tier 1 scoring

Tier 1 scoring applies only to creators with at least 3 sampled videos.

Percentile ranks are calculated within the eligible Tier 1 creator pool.

```text
creator_opportunity_score =
    0.40 * median_views_percentile
    + 0.40 * median_interactions_per_view_percentile
    + 0.20 * breakout_rate
```

Why these components:

- **Median views:** Represents typical observed reach while reducing the effect of a single viral outlier.
- **Median interactions per view:** Represents typical viewer response conditional on observed views.
- **Breakout rate:** Represents how often a creator’s sampled videos cleared the 218,800-view threshold.
- **Sampled video count:** Used as an evidence threshold rather than a score input, to avoid double counting evidence volume.

## Tier 2 watchlist scoring

The Tier 2 watchlist ranks individual videos, not creators.

Video percentiles are calculated across all supplied videos before filtering to creators with fewer than 3 sampled videos.

```text
video_opportunity_score =
    0.60 * views_percentile_all_videos
    + 0.40 * interactions_per_view_percentile_all_videos
```

Tier 2 leads are useful for validation prioritization, but they do not establish creator consistency, total audience size, future performance, or partnership suitability.

## Content context

The dashboard includes a compact recurring hashtag panel labeled:

> Recurring content context — hypotheses to validate

A hashtag appears only when it has:

- At least 3 sampled videos.
- At least 2 distinct creators.
- A non-missing primary hashtag value.

These patterns are possible campaign hypotheses, not causal content recommendations.

## Grounded Q&A flow

```text
Question
  -> Gemini selects an approved local function
  -> tools.py validates the selected tool and arguments
  -> tools.py queries precomputed Pandas tables from analysis.py
  -> Structured results and deterministic caveats return to Gemini
  -> Gemini writes a plain-English answer
```

The LLM is an explanation layer, not the analytical source of truth.

## Approved Q&A tools

Gemini can use only these read-only, validated local queries:

```text
get_top_creators(tier, metric, limit)
get_creator_profile(author_name)
compare_creators(author_names)
```

The LLM cannot:

- Read raw CSV rows.
- Run arbitrary Python or arbitrary data queries.
- Calculate scores, rankings, percentiles, or caveats.
- Access the web.
- Change the 3-video eligibility threshold.
- Claim follower counts, audience size, demographics, brand fit, or brand safety.

## Accuracy safeguards

All numerical claims are calculated locally in Pandas before Gemini is called.

The application keeps Q&A bounded by:

- Validated function names.
- Validated function arguments.
- Precomputed local DataFrames.
- JSON-serializable tool results.
- Deterministic Python-generated caveats.
- Readable error handling for missing API keys, network errors, API errors, and invalid tool calls.

## Limitations

The supplied export cannot determine:

- Follower count or total audience size.
- Follower growth.
- True follower-based engagement.
- Demographics, geography, language fit, or conversion.
- Brand fit or brand safety.
- Complete creator history.
- Future performance.

The sampling method is unknown. Because the source contains trending videos, it may overrepresent high-performing content.

Observed performance should be validated before outreach.

## Reproducible data audit

Run the exploratory audit:

```bash
python data_understanding.py
```

The audit checks:

- Dataset shape and schema.
- Missing values.
- Duplicate video IDs.
- Creator evidence distribution.
- Performance summaries.
- Interactions per view.
- Upload-date validity and date range.
- Author-name normalization.
- The fixed 75th-percentile breakout threshold.

## Demo notes

The dashboard tables and scoring are fully local and deterministic.

Gemini is used only for the optional grounded Q&A explanation layer. If Gemini is unavailable or rate-limited, the dashboard remains usable and displays a readable failure message without changing any locally calculated facts.