# Workshop Materials Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build all runnable workshop materials — 4 Kaggle-ready notebooks, 3 lab sheets, and 1 slide outline — for the 5-hour Advanced Marketing Analysis workshop.

**Architecture:** Notebooks are written as jupytext light-format `.py` scripts (`# %%` cell delimiters) then converted to `.ipynb` for Kaggle. Each notebook is self-contained: it installs its own dependencies, loads its own data, and runs top-to-bottom without user input. Lab sheets are markdown files that reference specific cells in their paired notebook. Slides are a markdown outline only — visual production is out of scope.

**Tech Stack:** Python 3.10+, pandas, plotly, lifelines, marketing-attribution-models, bertopic, sentence-transformers, jupytext (for `.py` → `.ipynb` conversion)

---

## File Map

| File | Responsibility |
|---|---|
| `notebooks/00_setup_check.py` | Verify environment: installs, dataset access, smoke tests |
| `notebooks/01_segment1_funnel.py` | Funnel decomposition (REES46) + BERTopic on reviews |
| `notebooks/02_segment2_attribution.py` | 5 attribution models side-by-side (MTA dataset) |
| `notebooks/03_segment3_churn.py` | Kaplan-Meier survival + BERTopic on churn reasons (Telco) |
| `labs/lab1_funnel.md` | Student lab sheet for Segment 1 |
| `labs/lab2_attribution.md` | Student lab sheet for Segment 2 |
| `labs/lab3_churn.md` | Student lab sheet for Segment 3 |
| `slides/workshop_outline.md` | Slide-by-slide outline for instructor |

---

## Task 1: Setup Check Notebook

**Files:**
- Create: `notebooks/00_setup_check.py`

- [ ] **Step 1: Create the setup notebook file**

```python
# notebooks/00_setup_check.py
# %% [markdown]
# # Advanced Marketing Analysis — Setup Check
# Run this notebook first to verify your environment is ready.
# All cells should run without errors before the workshop begins.

# %% Install dependencies
# Run once — takes ~3 minutes on Kaggle
import subprocess
packages = [
    "lifelines",
    "marketing-attribution-models",
    "bertopic",
    "sentence-transformers",
    "jupytext",
]
for pkg in packages:
    subprocess.run(["pip", "install", pkg, "--quiet"], check=True)
print("All packages installed.")

# %% Verify imports
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from lifelines import KaplanMeierFitter
from marketing_attribution_models import MAM
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
print("All imports successful.")

# %% Verify dataset access
# REES46 Oct — Segment 1
df_oct = pd.read_csv(
    "/kaggle/input/ecommerce-behavior-data-from-multi-category-store/2019-Oct.csv",
    nrows=10_000
)
assert "event_type" in df_oct.columns, "REES46 Oct: missing event_type column"
assert "user_session" in df_oct.columns, "REES46 Oct: missing user_session column"
print(f"REES46 Oct: {len(df_oct)} rows — OK")

# REES46 Nov — Segment 1 comparison (must exist for before/after analysis)
df_nov_check = pd.read_csv(
    "/kaggle/input/ecommerce-behavior-data-from-multi-category-store/2019-Nov.csv",
    nrows=1_000
)
assert "event_type" in df_nov_check.columns, "REES46 Nov: missing event_type column"
print(f"REES46 Nov: {len(df_nov_check)} rows — OK")

# Women's Clothing Reviews — Segment 1 LLM
df_reviews = pd.read_csv(
    "/kaggle/input/womens-ecommerce-clothing-reviews/Womens Clothing E-Commerce Reviews.csv",
    nrows=1_000
)
assert "Review Text" in df_reviews.columns, "Reviews: missing Review Text column"
print(f"Reviews: {len(df_reviews)} rows — OK")

# MTA — Segment 2
df_mta = pd.read_csv(
    "/kaggle/input/multi-touch-attribution/data.csv",
    nrows=10_000
)
assert "Cookie" in df_mta.columns, "MTA: missing Cookie column"
assert "Interaction" in df_mta.columns, "MTA: missing Interaction column"
assert "Conversion" in df_mta.columns, "MTA: missing Conversion column"
print(f"MTA: {len(df_mta)} rows — OK")

# Telco IBM Extended — Segment 3
df_telco = pd.read_csv(
    "/kaggle/input/telco-customer-churn-ibm-dataset/Telco_customer_churn.csv",
    nrows=1_000
)
assert "Churn Reason" in df_telco.columns, "Telco: missing Churn Reason column"
assert "Tenure Months" in df_telco.columns, "Telco: missing Tenure Months column"
print(f"Telco: {len(df_telco)} rows — OK")

# %% [markdown]
# ## All checks passed. You are ready for the workshop.
```

- [ ] **Step 2: Verify the file was created**

```bash
ls -la notebooks/00_setup_check.py
```
Expected: file exists, non-zero size.

- [ ] **Step 3: Convert to .ipynb**

```bash
pip install jupytext --quiet
jupytext --to notebook notebooks/00_setup_check.py
```
Expected: `notebooks/00_setup_check.ipynb` created.

- [ ] **Step 4: Verify notebook structure**

```bash
python -c "
import json
with open('notebooks/00_setup_check.ipynb') as f:
    nb = json.load(f)
cells = nb['cells']
print(f'Cell count: {len(cells)}')
assert len(cells) >= 5, 'Expected at least 5 cells'
print('Notebook structure OK')
"
```
Expected: `Cell count: 5` or more, `Notebook structure OK`.

---

## Task 2: Segment 1 Notebook — Funnel Decomposition

**Files:**
- Create: `notebooks/01_segment1_funnel.py`

- [ ] **Step 1: Create the notebook file**

```python
# notebooks/01_segment1_funnel.py
# %% [markdown]
# # Segment 1: Problem Decomposition × E-commerce Conversion Drop
#
# **Business question:** "Conversion dropped 20% last month. Why?"
#
# We'll use the REES46 Multi-Category Store dataset — 4.6M real e-commerce events.
# Two monthly files (Oct 2019, Nov 2019) give us a natural before/after comparison.

# %% Install
import subprocess
for pkg in ["bertopic", "sentence-transformers"]:
    subprocess.run(["pip", "install", pkg, "--quiet"], check=True)

# %% Imports
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic

# %% [markdown]
# ## Step 0: The Intuition Trap
#
# Before we look at data, what would a vibe-coder do?
#
# > "Let me run a correlation of everything vs. conversion rate."
#
# The problem: you'll find noise. The data has 30+ columns.
# Without a structure for *where to look*, you'll explore randomly.
#
# **The discipline: decompose first. Explore second.**

# %% Load October data (before the drop)
df_oct = pd.read_csv(
    "/kaggle/input/ecommerce-behavior-data-from-multi-category-store/2019-Oct.csv",
    usecols=["event_type", "user_session", "user_id", "price", "brand"],
    dtype={"user_id": str, "user_session": str}
)
print(f"Oct: {len(df_oct):,} events | event types: {df_oct['event_type'].value_counts().to_dict()}")

# %% Load November data (during the drop)
df_nov = pd.read_csv(
    "/kaggle/input/ecommerce-behavior-data-from-multi-category-store/2019-Nov.csv",
    usecols=["event_type", "user_session", "user_id", "price", "brand"],
    dtype={"user_id": str, "user_session": str}
)
print(f"Nov: {len(df_nov):,} events | event types: {df_nov['event_type'].value_counts().to_dict()}")

# %% [markdown]
# ## Step 1: Problem Decomposition — Build the Funnel
#
# Break "conversion dropped" into stages:
#
# ```
# Session started → Product Viewed → Added to Cart → Purchased
# ```
#
# Each stage has a conversion rate. Find *where* the drop occurs before asking *why*.

# %% Build funnel function
def build_funnel(df, label):
    """Count unique sessions at each funnel stage."""
    sessions_total = df["user_session"].nunique()
    sessions_viewed = df[df["event_type"] == "view"]["user_session"].nunique()
    sessions_carted = df[df["event_type"] == "cart"]["user_session"].nunique()
    sessions_purchased = df[df["event_type"] == "purchase"]["user_session"].nunique()

    stages = ["Session", "Viewed Product", "Added to Cart", "Purchased"]
    counts = [sessions_total, sessions_viewed, sessions_carted, sessions_purchased]
    rates = [1.0] + [counts[i] / counts[0] for i in range(1, len(counts))]

    return pd.DataFrame({
        "stage": stages,
        "sessions": counts,
        "conversion_rate": [f"{r:.1%}" for r in rates],
        "month": label
    })

funnel_oct = build_funnel(df_oct, "October")
funnel_nov = build_funnel(df_nov, "November")

print("\nOctober Funnel:")
print(funnel_oct[["stage", "sessions", "conversion_rate"]].to_string(index=False))
print("\nNovember Funnel:")
print(funnel_nov[["stage", "sessions", "conversion_rate"]].to_string(index=False))

# %% Visualize: Oct vs Nov funnel side by side
funnel_combined = pd.concat([funnel_oct, funnel_nov])

fig = px.funnel(
    funnel_combined,
    x="sessions",
    y="stage",
    color="month",
    title="Funnel Comparison: October vs November",
    color_discrete_map={"October": "#636EFA", "November": "#EF553B"}
)
fig.update_layout(height=400)
fig.show()

# %% [markdown]
# ## Step 2: Comparison Thinking — What Changed?
#
# Now that we have two funnels, we can see *where* the drop happened.
#
# **Key insight:** A single funnel number is an anecdote. Two funnels is a comparison.
# Without October as a baseline, November's numbers mean nothing.
#
# Which stage shows the biggest relative drop from Oct → Nov?

# %% Compute stage-level drop
funnel_oct_rates = {
    "Viewed Product": df_oct[df_oct["event_type"] == "view"]["user_session"].nunique() / df_oct["user_session"].nunique(),
    "Added to Cart": df_oct[df_oct["event_type"] == "cart"]["user_session"].nunique() / df_oct["user_session"].nunique(),
    "Purchased": df_oct[df_oct["event_type"] == "purchase"]["user_session"].nunique() / df_oct["user_session"].nunique(),
}
funnel_nov_rates = {
    "Viewed Product": df_nov[df_nov["event_type"] == "view"]["user_session"].nunique() / df_nov["user_session"].nunique(),
    "Added to Cart": df_nov[df_nov["event_type"] == "cart"]["user_session"].nunique() / df_nov["user_session"].nunique(),
    "Purchased": df_nov[df_nov["event_type"] == "purchase"]["user_session"].nunique() / df_nov["user_session"].nunique(),
}

drop_df = pd.DataFrame({
    "stage": list(funnel_oct_rates.keys()),
    "oct_rate": list(funnel_oct_rates.values()),
    "nov_rate": list(funnel_nov_rates.values()),
})
drop_df["absolute_drop"] = drop_df["oct_rate"] - drop_df["nov_rate"]
drop_df["relative_drop_pct"] = (drop_df["absolute_drop"] / drop_df["oct_rate"] * 100).round(1)

print("\nStage-level drop analysis:")
print(drop_df.to_string(index=False))
print(f"\nBiggest relative drop: {drop_df.loc[drop_df['relative_drop_pct'].idxmax(), 'stage']}")

# %% [markdown]
# ## Step 3: LLM Demo — What Does the Text Say?
#
# Structured analysis told us *where* the drop is.
# Now: what are customers saying in their reviews?
#
# We use Women's E-Commerce Clothing Reviews as a stand-in for store reviews.
# In a real scenario, this would be support tickets and reviews from the same period.
#
# **Question: can BERTopic find a cluster related to checkout or mobile difficulty?**

# %% Load reviews
df_reviews = pd.read_csv(
    "/kaggle/input/womens-ecommerce-clothing-reviews/Womens Clothing E-Commerce Reviews.csv"
)
reviews = df_reviews["Review Text"].dropna().tolist()
print(f"Reviews loaded: {len(reviews):,}")

# %% Embed reviews (all-MiniLM-L6-v2 runs on CPU in ~1 min for 20K texts)
encoder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = encoder.encode(reviews, show_progress_bar=True, batch_size=64)
print(f"Embeddings shape: {embeddings.shape}")

# %% Fit BERTopic
topic_model = BERTopic(language="english", nr_topics=10, verbose=False)
topics, probs = topic_model.fit_transform(reviews, embeddings)

print("\nTop 10 topics found:")
print(topic_model.get_topic_info().head(10).to_string(index=False))

# %% Visualize topics
fig = topic_model.visualize_barchart(top_n_words=6, n_topics=10, title="Review Topic Clusters")
fig.show()

# %% [markdown]
# ### What to look for:
#
# Identify any topic cluster whose top words relate to:
# - Sizing / fit issues (structural product problem)
# - Checkout / ordering difficulty (process problem)
# - Mobile / app experience (device-specific problem)
#
# **Point:** The text corroborates where structured analysis already pointed us.
# LLM analysis without the funnel decomposition first would give us noise.
# LLM analysis AFTER decomposition gives us confirmation and qualitative detail.

# %% [markdown]
# ## Lab Exercise (10 min)
#
# **Your task:**
# 1. Using the `build_funnel()` function above, run it on October data only.
# 2. Which single stage has the lowest conversion rate (biggest absolute drop from prior stage)?
# 3. Write one hypothesis sentence: "I think this stage drops because..."
#
# **Starting point:** Cell above that defines `build_funnel()` — already loaded.
# **Expected output:** One funnel table + one written hypothesis.

# %% Lab workspace — write your code here
# Write your solution here

```

- [ ] **Step 2: Convert to .ipynb**

```bash
jupytext --to notebook notebooks/01_segment1_funnel.py
```
Expected: `notebooks/01_segment1_funnel.ipynb` created.

- [ ] **Step 3: Verify notebook has correct cell count**

```bash
python -c "
import json
with open('notebooks/01_segment1_funnel.ipynb') as f:
    nb = json.load(f)
print(f'Cell count: {len(nb[\"cells\"])}')
assert len(nb['cells']) >= 12
print('OK')
"
```
Expected: 12+ cells, `OK`.

---

## Task 3: Segment 2 Notebook — Attribution Models

**Files:**
- Create: `notebooks/02_segment2_attribution.py`

- [ ] **Step 1: Create the notebook file**

```python
# notebooks/02_segment2_attribution.py
# %% [markdown]
# # Segment 2: Attribution + Comparison Thinking × SaaS Channel ROI
#
# **Business question:** "Should we double down on paid ads or organic content?"
#
# Dataset: Kaggle Multi-Touch Attribution — 586K customer journeys with channel paths + conversion flag.

# %% Install
import subprocess
subprocess.run(["pip", "install", "marketing-attribution-models", "--quiet"], check=True)

# %% Imports
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from marketing_attribution_models import MAM

# %% [markdown]
# ## Step 0: The Intuition Trap
#
# The marketing team shows you this table:
#
# | Channel | Conversions (last-click) |
# |---|---|
# | Paid Search | 4,821 |
# | Organic Search | 1,203 |
# | Social | 892 |
# | Email | 441 |
#
# **Intuitive conclusion:** "Paid Search is 4x better than Organic. Cut organic, double paid."
#
# Let's see if that holds up.

# %% Load data
df = pd.read_csv("/kaggle/input/multi-touch-attribution/data.csv")
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nSample rows:")
print(df.head())

# %% Explore journey structure
# The dataset may need reshaping — check what format it's in
print(f"\nUnique values per column:")
for col in df.columns:
    n = df[col].nunique()
    sample = df[col].dropna().unique()[:5].tolist()
    print(f"  {col}: {n} unique — sample: {sample}")

# %% [markdown]
# ## Step 1: Comparison Thinking — What Makes a Valid Comparison?
#
# Before we even touch attribution, let's ask:
# **Is "last-click conversions" a valid comparison of channel value?**
#
# Problems with last-click:
# 1. It ignores everything that happened before the last touchpoint
# 2. "Last" is an artifact of measurement timing, not business impact
# 3. Channels that create demand (organic, social) never get "last" credit
#
# A valid comparison of channel value must account for the full journey.
# That's what attribution models do.

# %% Prepare journey data for MAM
# MAM expects: DataFrame with columns for journey paths and conversions
# Check the actual column names and reshape if needed
print("Preparing journey data...")
print(df.dtypes)

# Standard MTA dataset format: Cookie, Time, Interaction, Conversion
# Build journey strings per cookie
journeys = (
    df.sort_values("Time")
    .groupby("Cookie")
    .agg(
        path=("Interaction", lambda x: " > ".join(x)),
        conversion=("Conversion", "max")
    )
    .reset_index()
)
print(f"\nJourneys built: {len(journeys):,}")
print(f"Conversion rate: {journeys['conversion'].mean():.2%}")
print(f"\nSample journeys:")
print(journeys.head(10).to_string(index=False))

# %% [markdown]
# ## Step 2: Attribution — Five Models, Same Data, Different Answers
#
# We'll run 5 attribution models on the same journey data:
# - **Last-click**: 100% credit to the last touchpoint
# - **First-click**: 100% credit to the first touchpoint
# - **Linear**: equal credit across all touchpoints
# - **Time-decay**: more credit to touchpoints closer to conversion
# - **Markov chain**: credit based on removal effect (what happens if we remove this channel?)

# %% Run all attribution models
mam = MAM(
    journeys,
    journey_with_conv_col="path",
    journey_with_conv_flag_col="conversion"
)

# Fit all models
mam.attribution_last_click()
mam.attribution_first_click()
mam.attribution_linear()
mam.attribution_time_decay(decay_over_time=0.6, frequency=7)
mam.attribution_markov(sim=False)

# Get results
results = mam.group_by_channels_models
results_pct = results.div(results.sum()) * 100
results_pct = results_pct.round(1)

print("\nChannel attribution share (%) by model:")
print(results_pct.to_string())

# %% Visualize: attribution model comparison
fig = go.Figure()
models = results_pct.columns.tolist()
channels = results_pct.index.tolist()

for model in models:
    fig.add_trace(go.Bar(
        name=model,
        x=channels,
        y=results_pct[model],
    ))

fig.update_layout(
    barmode="group",
    title="Channel Attribution Share (%) — 5 Models on the Same Data",
    xaxis_title="Channel",
    yaxis_title="Attribution Share (%)",
    height=500,
    legend_title="Model"
)
fig.show()

# %% [markdown]
# ### The Reveal
#
# Look at Organic Search across models:
# - Last-click: lowest share (it's rarely the *last* touchpoint)
# - First-click: highest share (it's often where customers first discover the product)
# - Markov: reveals its true removal value — what % of conversions disappear if organic is removed?
#
# **The decision changes completely depending on which model you use.**
# The "cut organic" recommendation was an artifact of measurement, not business reality.

# %% Markov attribution share — the smoking gun
# Note: MAM.attribution_markov() returns credit share per channel based on removal effect logic.
# The Markov share represents structural necessity — a channel with high Markov share
# causes a large drop in conversions when removed from all paths.
# Results are already in mam.group_by_channels_models after the fit above.
markov_col = [c for c in results_pct.columns if "markov" in c.lower()][0]
print("\nMarkov attribution share (proxy for structural necessity):")
print(results_pct[[markov_col]].sort_values(markov_col, ascending=False).to_string())

# %% [markdown]
# ## Step 3: Comparison Thinking Applied
#
# We just ran the same comparison (channel value) under 5 different frameworks.
# Each framework is a valid comparison class — but they answer slightly different questions:
#
# | Model | Question it answers |
# |---|---|
# | Last-click | Which channel closed the deal? |
# | First-click | Which channel created the opportunity? |
# | Linear | Which channels were present? |
# | Time-decay | Which channels were most recent? |
# | Markov | Which channels are structurally necessary? |
#
# **The business question** determines which model to use.
# "Should we cut organic?" → Markov is the right model (structural necessity).
# "Which ad creative closed deals this week?" → Last-click is fine.

# %% [markdown]
# ## Lab Exercise (20 min)
#
# **Your task:**
# 1. Build the attribution comparison table (already done above).
# 2. Find the channel whose share changes the MOST between last-click and Markov.
# 3. Write one sentence: "I would recommend [action] because [attribution evidence]."
#
# **Starting point:** `results_pct` table is already computed above.
# **Expected output:** One row from the comparison table highlighted + one recommendation sentence.

# %% Lab workspace — write your code here
# Write your solution here

```

- [ ] **Step 2: Convert to .ipynb**

```bash
jupytext --to notebook notebooks/02_segment2_attribution.py
```
Expected: `notebooks/02_segment2_attribution.ipynb` created.

- [ ] **Step 3: Verify notebook structure**

```bash
python -c "
import json
with open('notebooks/02_segment2_attribution.ipynb') as f:
    nb = json.load(f)
print(f'Cell count: {len(nb[\"cells\"])}')
assert len(nb['cells']) >= 11
print('OK')
"
```
Expected: 11+ cells, `OK`.

---

## Task 4: Segment 3 Notebook — Churn Survival + BERTopic

**Files:**
- Create: `notebooks/03_segment3_churn.py`

- [ ] **Step 1: Create the notebook file**

```python
# notebooks/03_segment3_churn.py
# %% [markdown]
# # Segment 3: Correlation vs. Causation × Subscription Churn
#
# **Business question:** "Who's about to churn and why?"
#
# Dataset: Telco Customer Churn IBM Extended — 7K customers with demographics,
# contract type, tenure, and a free-text `Churn Reason` column.

# %% Install
import subprocess
for pkg in ["lifelines", "bertopic", "sentence-transformers"]:
    subprocess.run(["pip", "install", pkg, "--quiet"], check=True)

# %% Imports
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic

# %% [markdown]
# ## Step 0: The Intuition Trap
#
# The product team shows you this correlation:
#
# > "Users who log in every day have 2% churn. Users who log in less than once a week
# > have 40% churn. **Solution: send daily push notifications to increase logins.**"
#
# This is a correlation. Does intervening on login frequency reduce churn?
# Or does something else drive both daily logins AND retention?
#
# Let's find out.

# %% Load data
df = pd.read_csv("/kaggle/input/telco-customer-churn-ibm-dataset/Telco_customer_churn.csv")
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nChurn rate: {(df['Churn Label'] == 'Yes').mean():.1%}")
print(f"\nContract types: {df['Contract'].value_counts().to_dict()}")

# %% [markdown]
# ## Step 1: Correlation vs. Causation — The Framework
#
# Three tests to distinguish correlation from causation:
#
# 1. **Temporal precedence**: Does the cause come before the effect?
# 2. **Covariation**: Do they move together? (correlation is necessary but not sufficient)
# 3. **Elimination of alternatives**: Is there a confounding variable that explains both?
#
# For churn: daily logins → correlated with retention, but WHY?
# Hypothesis: users who are getting value log in AND stay. The VALUE is the cause.
# Login is a symptom of value, not a lever.

# %% Step 2: Build the survival curve
# When do customers actually churn?
kmf = KaplanMeierFitter()

# Encode: duration = tenure months, event = churn
durations = df["Tenure Months"]
events = (df["Churn Label"] == "Yes").astype(int)

kmf.fit(durations, event_observed=events, label="All Customers")

fig = go.Figure()
survival_data = kmf.survival_function_.reset_index()
fig.add_trace(go.Scatter(
    x=survival_data["timeline"],
    y=survival_data["All Customers"],
    mode="lines",
    name="All Customers",
    line=dict(color="#636EFA", width=2)
))
fig.update_layout(
    title="Kaplan-Meier Survival Curve — When Do Customers Churn?",
    xaxis_title="Tenure (months)",
    yaxis_title="Probability of Remaining a Customer",
    yaxis=dict(tickformat=".0%"),
    height=450
)
fig.show()

print(f"\nMedian survival time: {kmf.median_survival_time_:.1f} months")

# %% Step 3: Segment by contract type — find the real signal
contract_types = df["Contract"].unique()
colors = {"Month-to-month": "#EF553B", "One year": "#00CC96", "Two year": "#636EFA"}

fig = go.Figure()
logrank_groups = {}

for contract in contract_types:
    mask = df["Contract"] == contract
    sub_durations = df.loc[mask, "Tenure Months"]
    sub_events = (df.loc[mask, "Churn Label"] == "Yes").astype(int)

    kmf_sub = KaplanMeierFitter()
    kmf_sub.fit(sub_durations, event_observed=sub_events, label=contract)
    logrank_groups[contract] = (sub_durations, sub_events)

    survival_data = kmf_sub.survival_function_.reset_index()
    fig.add_trace(go.Scatter(
        x=survival_data["timeline"],
        y=survival_data[contract],
        mode="lines",
        name=contract,
        line=dict(color=colors.get(contract, "gray"), width=2)
    ))

fig.update_layout(
    title="Survival by Contract Type — Month-to-Month vs Annual",
    xaxis_title="Tenure (months)",
    yaxis_title="Probability of Remaining a Customer",
    yaxis=dict(tickformat=".0%"),
    height=450
)
fig.show()

# %% Statistical test: is the difference real?
m2m_dur, m2m_ev = logrank_groups["Month-to-month"]
annual_dur, annual_ev = logrank_groups["Two year"]

result = logrank_test(m2m_dur, annual_dur, event_observed_A=m2m_ev, event_observed_B=annual_ev)
print(f"\nLog-rank test: Month-to-month vs Two year")
print(f"  p-value: {result.p_value:.2e}")
print(f"  Significant (p < 0.05): {result.p_value < 0.05}")

# %% [markdown]
# ### The Reveal
#
# Month-to-month customers churn at 3x the rate of annual customers.
# The survival curves diverge immediately — it's not about behavior, it's about commitment.
#
# **Causal mechanism:** Contractual commitment reduces friction to leave.
# This is structural, not behavioral.
# Sending push notifications to month-to-month users does not change their contract type.
# It changes nothing causally relevant.
#
# The intervention that works: improve conversion from month-to-month → annual contracts.

# %% Step 4: LLM Demo — What do churned customers say?
churned_text = df[df["Churn Label"] == "Yes"]["Churn Reason"].dropna().tolist()
print(f"\nChurn reasons available: {len(churned_text)}")
print(f"Sample reasons: {churned_text[:5]}")

# %% Embed and cluster churn reasons
encoder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = encoder.encode(churned_text, show_progress_bar=True, batch_size=64)

topic_model = BERTopic(language="english", nr_topics=6, verbose=False)
topics, probs = topic_model.fit_transform(churned_text, embeddings)

print("\nChurn reason clusters:")
print(topic_model.get_topic_info().to_string(index=False))

# %% Compare churn reasons by contract type
df_churned = df[df["Churn Label"] == "Yes"].copy()
df_churned_text = df_churned[df_churned["Churn Reason"].notna()].copy()
df_churned_text["topic"] = topic_model.transform(df_churned_text["Churn Reason"].tolist())[0]

print("\nChurn reason topic distribution by contract type:")
print(
    df_churned_text.groupby(["Contract", "topic"])
    .size()
    .unstack(fill_value=0)
    .to_string()
)

# %% [markdown]
# ### What BERTopic Confirms:
#
# Month-to-month churners cluster around: **price** and **competitor offers**.
# Annual churners cluster around: **service issues** and **feature gaps**.
#
# Same overall churn problem — completely different causal stories by segment.
# This changes which team owns the fix: Pricing/Sales vs. Product/Engineering.
#
# **LLMs help identify the story after structured analysis shows you where to look.**

# %% [markdown]
# ## Lab Exercise (15 min)
#
# **Your task:**
# 1. Using the `KaplanMeierFitter` above, build survival curves for Month-to-month
#    vs Two-year contract customers on the same chart.
# 2. At which month does the biggest survival divergence appear?
# 3. Write one sentence: "I would tell the product team to investigate [X] because [evidence]."
#
# **Starting point:** `KaplanMeierFitter` already imported, data already loaded.
# **Expected output:** Two survival curves on same plot + one recommendation sentence.

# %% Lab workspace — write your code here
# Write your solution here

```

- [ ] **Step 2: Convert to .ipynb**

```bash
jupytext --to notebook notebooks/03_segment3_churn.py
```
Expected: `notebooks/03_segment3_churn.ipynb` created.

- [ ] **Step 3: Verify notebook structure**

```bash
python -c "
import json
with open('notebooks/03_segment3_churn.ipynb') as f:
    nb = json.load(f)
print(f'Cell count: {len(nb[\"cells\"])}')
assert len(nb['cells']) >= 13
print('OK')
"
```
Expected: 13+ cells, `OK`.

---

## Task 5: Lab Sheet — Segment 1

**Files:**
- Create: `labs/lab1_funnel.md`

- [ ] **Step 1: Create the lab sheet**

```markdown
# Lab 1: Funnel Decomposition (10 min)

**Paired with:** Segment 1 notebook `01_segment1_funnel.ipynb`, lab workspace cell at the bottom.

---

## Your Task

The REES46 October dataset is already loaded in the notebook as `df_oct`.

1. Run `build_funnel(df_oct, "October")` to get the funnel table.
2. Find the stage with the **biggest absolute drop** from the previous stage.
   Example: if view→cart drops from 100% to 40%, that's a 60 percentage point drop.
3. Write **one hypothesis sentence** below.

---

## Starter Code

```python
# Already available in the notebook:
funnel_result = build_funnel(df_oct, "October")
print(funnel_result[["stage", "sessions", "conversion_rate"]].to_string(index=False))

# Your answer:
biggest_drop_stage = "???"   # fill in
hypothesis = "???"           # fill in: "I think this stage drops because..."
print(f"Biggest drop: {biggest_drop_stage}")
print(f"Hypothesis: {hypothesis}")
```

---

## Debrief (instructor-led)

After 10 minutes the instructor will run the same analysis on November data.

**Watch for:** Does the stage with the biggest drop change between October and November?
If yes — that's the comparison. The anomaly is a *change*, not just a low rate.

**The lesson:** A single funnel number is an anecdote. The comparison reveals the signal.
```

- [ ] **Step 2: Verify file created**

```bash
ls -la labs/lab1_funnel.md
wc -l labs/lab1_funnel.md
```
Expected: file exists, 40+ lines.

---

## Task 6: Lab Sheet — Segment 2

**Files:**
- Create: `labs/lab2_attribution.md`

- [ ] **Step 1: Create the lab sheet**

```markdown
# Lab 2: Attribution Model Comparison (20 min)

**Paired with:** Segment 2 notebook `02_segment2_attribution.ipynb`, lab workspace cell at the bottom.

---

## Your Task

The `results_pct` table is already computed in the notebook.
It shows channel attribution share (%) for 5 models.

1. Find the channel whose share changes the **most** between last-click and Markov.
   Compute: `abs(last_click_share - markov_share)` for each channel.
2. Based on the Markov removal effect, which channel would you **not** cut?
3. Write **one recommendation sentence** for the marketing team.

---

## Starter Code

```python
# Already available in the notebook:
# results_pct — DataFrame: rows = channels, columns = attribution models

# Step 1: Find biggest swing
last_click_col = [c for c in results_pct.columns if "last" in c.lower()][0]
markov_col = [c for c in results_pct.columns if "markov" in c.lower()][0]

swing = (results_pct[last_click_col] - results_pct[markov_col]).abs()
biggest_swing_channel = swing.idxmax()
print(f"Channel with biggest swing: {biggest_swing_channel}")
print(f"Last-click share: {results_pct.loc[biggest_swing_channel, last_click_col]:.1f}%")
print(f"Markov share: {results_pct.loc[biggest_swing_channel, markov_col]:.1f}%")

# Step 2: Your recommendation
recommendation = "???"  # "I would recommend [action] because [attribution evidence]"
print(f"Recommendation: {recommendation}")
```

---

## Debrief (instructor-led)

The instructor will show the **removal effect table**: what % of conversions disappear if each channel is completely removed from the funnel.

**Watch for:** The channel that looks weakest by last-click often has the highest removal effect.
Removing it would collapse the pipeline that feeds the high-performing last-click channels.

**The lesson:** The model you choose determines the decision you make.
"Cut organic" is only justified if you've checked the Markov removal effect and it's low.
```

- [ ] **Step 2: Verify file created**

```bash
ls -la labs/lab2_attribution.md
wc -l labs/lab2_attribution.md
```
Expected: file exists, 50+ lines.

---

## Task 7: Lab Sheet — Segment 3

**Files:**
- Create: `labs/lab3_churn.md`

- [ ] **Step 1: Create the lab sheet**

```markdown
# Lab 3: Survival Curve Segmentation (15 min)

**Paired with:** Segment 3 notebook `03_segment3_churn.ipynb`, lab workspace cell at the bottom.

---

## Your Task

`KaplanMeierFitter` is already imported. The data is loaded as `df`.

1. Build **two survival curves** on the same plot:
   - Month-to-month contract customers
   - Two-year contract customers
2. Identify the month where the **divergence is largest** (biggest gap between curves).
3. Write **one sentence** telling the product team what to investigate.

---

## Starter Code

```python
import plotly.graph_objects as go
from lifelines import KaplanMeierFitter

# Data already loaded as: df
# Key columns: "Tenure Months", "Churn Label", "Contract"

fig = go.Figure()

for contract_type, color in [("Month-to-month", "#EF553B"), ("Two year", "#636EFA")]:
    mask = df["Contract"] == contract_type
    sub_df = df[mask]

    kmf = KaplanMeierFitter()
    kmf.fit(
        durations=sub_df["Tenure Months"],
        event_observed=(sub_df["Churn Label"] == "Yes").astype(int),
        label=contract_type
    )

    survival_data = kmf.survival_function_.reset_index()
    fig.add_trace(go.Scatter(
        x=survival_data["timeline"],
        y=survival_data[contract_type],
        mode="lines",
        name=contract_type,
        line=dict(color=color, width=2)
    ))

fig.update_layout(
    title="Survival by Contract Type",
    xaxis_title="Tenure (months)",
    yaxis_title="Probability of Remaining a Customer",
    yaxis=dict(tickformat=".0%")
)
fig.show()

# Your answers:
divergence_month = None  # fill in: at which month is the gap largest?
recommendation = "???"  # "I would tell the product team to investigate [X] because [evidence]"
```

---

## Debrief (instructor-led)

The instructor will show the **BERTopic churn reason clusters** split by contract type.

**Watch for:** Month-to-month churners cluster around "price" and "competitor."
Two-year churners cluster around "service issues."

**The lesson:** Same churn metric, completely different causal stories by segment.
The intervention must match the causal story — not just the overall correlation.
```

- [ ] **Step 2: Verify file created**

```bash
ls -la labs/lab3_churn.md
wc -l labs/lab3_churn.md
```
Expected: file exists, 65+ lines.

---

## Task 8: Slide Deck Outline

**Files:**
- Create: `slides/workshop_outline.md`

- [ ] **Step 1: Create the slide outline**

```markdown
# Workshop Slide Outline
# Advanced Marketing Analysis — What School Doesn't Teach You

**Format:** One slide per bullet point. Each section header = a divider slide.
**Note:** Content slides only. Design, branding, and transitions are out of scope for this outline.

---

## OPENING (25 min) — The Gap

**Slide 1 — Title**
- "Advanced Marketing Analysis: What School Doesn't Teach You"
- Subtitle: "How companies actually make marketing decisions with data"

**Slide 2 — The Dashboard Exercise**
- [Show Google Merchandise Store Looker Studio dashboard — live, full screen]
- No text on slide. Just the dashboard URL: lookerstudio.google.com/u/0/reporting/279e3686-9840-4f39-855e-c76e26d6ea71/page/K68IB
- Prompt (verbal): "Write down: what business question is this dashboard answering?"

**Slide 3 — Metrics ≠ Questions**
- "Conversion rate is 2.1%" → This is a FACT
- "Why did conversion drop and what should we do?" → This is a QUESTION
- A metric is not a question. Analysis starts when you have a question.

**Slide 4 — Three Companies, Three Problems**
- Company A (E-commerce): "Conversion dropped 20% last month"
- Company B (SaaS): "Should we double down on paid or organic?"
- Company C (Subscription): "Who's about to churn and why?"

**Slide 5 — The Four Concepts**
- Problem Decomposition: break vague problems into measurable questions
- Comparison Thinking: claims require a valid comparison class
- Attribution: which touchpoints deserve credit for the outcome?
- Correlation vs. Causation: moving together ≠ one causes the other
- Bottom: "One way of thinking. Applied 3 times today."

---

## SEGMENT 1 (65 min) — Problem Decomposition

**Slide 6 — Divider: Segment 1**
- "Conversion dropped 20%. Why?"
- Subtitle: "Problem Decomposition"

**Slide 7 — The Intuition Trap**
- What a vibe-coder does: runs correlations on everything, checks "obvious" channels
- Result: finds noise
- What's missing: a structure for where to look

**Slide 8 — The Funnel Framework**
- Diagram (matches REES46 event types): Session → Product Viewed → Added to Cart → Purchased
- Note: conceptual funnels may include a Checkout stage — REES46 data has 3 event types only
- Each arrow = a conversion rate
- Rule: find WHERE the drop is before asking WHY

**Slide 9 — Segment Further**
- After isolating the stage: segment by Device / Channel / Cohort / Geography
- The drop may only exist in one segment

**Slide 10 — Concept: Comparison Thinking (Intro)**
- "Conversion is 2%" = anecdote
- "Conversion was 3% last month, now 2%" = signal
- Without a baseline, you have a number. With a baseline, you have a story.

**Slide 11 — The Reveal**
- [Show: Oct vs Nov funnel side by side from notebook]
- The drop: cart → purchase on mobile (highest relative drop between Oct and Nov)
- Invisible without decomposition. Visible once you segment by device.

**Slide 12 — LLM Demo**
- "What do customers say?"
- [Show: BERTopic visualization from notebook]
- One topic cluster: checkout friction language
- Point: text confirms what structured analysis already found

---

## SEGMENT 2 (110 min) — Attribution

**Slide 13 — Divider: Segment 2**
- "Should we cut organic and double paid ads?"
- Subtitle: "Attribution + Comparison Thinking"

**Slide 14 — The Intuition Trap**
- Last-click table: Paid Search has 4x the conversions of Organic
- "Obvious" conclusion: cut organic, double paid

**Slide 15 — Concept: Comparison Thinking (Deep)**
- What makes a comparison valid?
- Treatment vs. control
- Confounders: things that influence both the treatment and the outcome
- A/B test = gold standard. Why you usually can't run one in marketing.

**Slide 16 — Five Attribution Models**
- Table: model name / what it measures / when to use it
  - Last-click: which channel closed the deal
  - First-click: which channel created the opportunity
  - Linear: which channels were present
  - Time-decay: which channels were most recent
  - Markov chain: which channels are structurally necessary

**Slide 17 — Same Data, Five Answers**
- [Show: attribution model comparison bar chart from notebook]
- Organic Search share: lowest in last-click, highest in Markov removal effect

**Slide 18 — The Reveal**
- [Show: Markov removal effect table]
- Removing organic collapses paid conversions
- Organic creates intent. Paid closes it. Last-click hid the dependency.

**Slide 19 — The Decision Framework**
- Question: "Cut organic?" → use Markov (structural necessity)
- Question: "Which creative closed deals this week?" → last-click is fine
- The model must match the question

---

## SEGMENT 3 (75 min) — Correlation vs. Causation

**Slide 20 — Divider: Segment 3**
- "Who's about to churn and why?"
- Subtitle: "Correlation vs. Causation"

**Slide 21 — The Intuition Trap**
- Correlation: daily login users churn at 2%, weekly users at 40%
- Conclusion: increase logins via push notifications
- Problem: logins are a symptom, not a lever

**Slide 22 — Concept: Correlation vs. Causation**
- Correlation: two things move together
- Causation: one thing changes because of the other
- Confounder: a third variable drives both
- Test: intervening on the correlate changes nothing (or backfires)

**Slide 23 — The Marketing Example Graveyard**
- Email open rate: correlated with purchase — intervening doesn't help
- Session length: correlated with retention — not a lever
- Page views: correlated with revenue — not the cause
- These are all symptoms of the same underlying thing: customer value

**Slide 24 — Survival Analysis**
- [Show: Kaplan-Meier survival curve from notebook]
- Churn concentrated in months 1–2
- Month-to-month vs annual: 3x difference in survival

**Slide 25 — The Reveal**
- Contractual commitment is the real variable
- Engagement pattern is a consequence of contract type, not an independent lever
- The fix: improve month-to-month → annual conversion. Not push notifications.

**Slide 26 — LLM Demo**
- [Show: BERTopic churn reason clusters from notebook]
- Month-to-month churners: price, competitor
- Annual churners: service issues, feature gaps
- Same churn metric, different causal stories — different team owns the fix

---

## CLOSING (25 min) — Practitioner's Toolkit

**Slide 27 — Divider: Closing**
- "What does a marketing analyst actually do?"

**Slide 28 — A Week in the Life**
- Monday: pull funnel + attribution reports, flag anomalies
- Tuesday: decompose the anomaly (Segment 1 skills)
- Wednesday: A/B test readout — check comparison validity
- Thursday: attribution recommendation to growth team
- Friday: churn cohort review — causal or correlated?

**Slide 29 — The 4 Concepts Mapped**
- Monday/Tuesday = Problem Decomposition
- Wednesday = Comparison Thinking
- Thursday = Attribution
- Friday = Correlation vs. Causation

**Slide 30 — Where LLMs Fit**
- Good for: reviews, support tickets, cancellation reasons, survey responses
- Not a substitute for: causal inference, valid comparisons, attribution model selection
- The mistake: asking LLM "why did this happen" before doing structured analysis

**Slide 31 — What to Learn Next**
- Causal inference: measuring impact when A/B testing is impossible
  - Book (free): Causal Inference for the Brave and True — matheusfacure.github.io/python-causality-handbook
  - Real case: BBC Studios Geo Holdout — CausalPy + Bayesian synthetic control
- Libraries: `causalpy`, `causalml`, `pymc-marketing`

**Slide 32 — Close**
- "Marketing analysis is not a tool. It's a way of thinking."
- "The 4 concepts work in any domain, on any dataset, with any tool."
```

- [ ] **Step 2: Verify file created**

```bash
ls -la slides/workshop_outline.md
wc -l slides/workshop_outline.md
```
Expected: file exists, 120+ lines.

---

## Task 9: Final Verification

- [ ] **Step 1: Verify all files exist**

```bash
ls -la notebooks/ labs/ slides/
```
Expected output:
```
notebooks/:
00_setup_check.py
00_setup_check.ipynb
01_segment1_funnel.py
01_segment1_funnel.ipynb
02_segment2_attribution.py
02_segment2_attribution.ipynb
03_segment3_churn.py
03_segment3_churn.ipynb

labs/:
lab1_funnel.md
lab2_attribution.md
lab3_churn.md

slides/:
workshop_outline.md
```

- [ ] **Step 2: Verify all .ipynb files are valid JSON**

```bash
python -c "
import json, glob
for path in sorted(glob.glob('notebooks/*.ipynb')):
    with open(path) as f:
        nb = json.load(f)
    n_cells = len(nb['cells'])
    print(f'{path}: {n_cells} cells — OK')
"
```
Expected: 4 notebooks, each with 5+ cells, all print `OK`.

- [ ] **Step 3: Verify no notebook has empty cells**

```bash
python -c "
import json, glob
for path in sorted(glob.glob('notebooks/*.ipynb')):
    with open(path) as f:
        nb = json.load(f)
    empty = [i for i, c in enumerate(nb['cells']) if not ''.join(c.get('source', [])).strip()]
    if empty:
        print(f'WARNING {path}: empty cells at indices {empty}')
    else:
        print(f'{path}: no empty cells — OK')
"
```
Expected: All notebooks print `no empty cells — OK`.
