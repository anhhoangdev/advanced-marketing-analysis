# notebooks/02_segment2_attribution.py
# %% [markdown]
# # Chapter 2: The Suspects
#
# ## Attribution + Comparison Thinking x SaaS Channel ROI
#
# *Five marketing channels. One is taking credit it doesn't deserve.*
#
# ---
#
# In Chapter 1, we found the crime scene -- the conversion drop was hiding
# in mobile checkout, not traffic. But now the investigation gets harder.
#
# The CFO's attribution report says paid ads are responsible for 60% of
# conversions. She wants to cut organic content and double the paid budget.
# The content team says this will destroy the pipeline. Both sides have data.
# Both sides are confident. Both sides cannot be right.
#
# Before we accept that conclusion, let me tell you about two companies
# that believed their attribution reports.

# %% [markdown]
# ---
# ## The Hook: When the Dashboard Lies
#
# ### Story 1: eBay discovers paid search ads are worthless
#
# In 2013, eBay partnered with economists at the National Bureau of Economic
# Research to run one of the largest controlled experiments in digital advertising
# history. They systematically **turned off paid search ads** in randomly selected
# geographic markets and measured the effect on sales.
#
# The result was devastating: for branded searches ("eBay shoes"), turning off ads
# had **virtually zero effect on sales**. People who searched for eBay were going
# to click on eBay whether they saw an ad or not. The organic listing captured
# the traffic. eBay had been paying Google for clicks it was getting for free.
#
# The attribution system told eBay that paid search was one of their most valuable
# channels. The controlled experiment told them it was close to worthless for their
# existing customer base.
#
# **Source:** Blake, Nosko & Tadelis (2015). "Consumer Heterogeneity and Paid Search
# Effectiveness." *Econometrica*, 83(1), 155-174.
# [NBER Working Paper](https://faculty.haas.berkeley.edu/stadelis/tadelis.pdf)
#
# ### Story 2: P&G cuts $200 million in digital ads -- nothing happens
#
# In 2017, Procter & Gamble -- the world's largest advertiser -- cut $200 million
# from its digital advertising budget. The stated reason was concern about ad fraud,
# brand safety, and viewability. But the unstated question was: *were these ads
# doing anything?*
#
# The answer, per P&G's own CFO Jon Moeller: **"We didn't see a reduction in
# growth rate."** Sales were unaffected. $200 million in annual spending had
# produced no measurable incremental revenue.
#
# **Source:** [Wall Street Journal](https://www.wsj.com/articles/p-g-cuts-more-than-100-million-in-largely-ineffective-digital-ads-1501191104),
# [Marketing Week](https://www.marketingweek.com/pg-cuts-200m-digital-ad-spend/)
#
# ### The pattern
#
# Both companies had dashboards that said "everything is fine." Both dashboards
# were wrong. The attribution model was giving credit to channels that weren't
# actually driving the outcome. Today you'll see exactly how this happens --
# and why the model you choose changes the business recommendation entirely.

# %% Install
import subprocess
subprocess.run(["pip", "install", "marketing-attribution-models", "--quiet"], check=True)

# %% Imports
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from marketing_attribution_models import MAM

# %% Load data
df = pd.read_csv("/kaggle/input/multi-touch-attribution/data.csv")
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nSample rows:")
print(df.head())

# %% Explore journey structure
print(f"\nUnique values per column:")
for col in df.columns:
    n = df[col].nunique()
    sample = df[col].dropna().unique()[:5].tolist()
    print(f"  {col}: {n} unique — sample: {sample}")

# %% [markdown]
# ---
# ## The Prediction Challenge: Write Your Budget Allocation
#
# Before we run any models, you need to commit to a decision.
#
# Here is the last-click attribution report from this dataset. This is what
# the marketing team's dashboard shows the CMO every Monday morning:
#
# | Channel | Last-Click Conversions | % of Total |
# |---|---|---|
# | Paid Search | 312 | 38% |
# | Display Ads | 198 | 24% |
# | Organic Search | 143 | 17% |
# | Email | 112 | 14% |
# | Social Media | 57 | 7% |
#
# You are the marketing analyst. The CMO asks you to recommend next quarter's
# budget allocation. Total budget: **$500,000**.
#
# **Instructions:**
#
# 1. Write your allocation on paper. Five channels, must sum to $500K.
# 2. Do NOT discuss with neighbors.
# 3. You have 3 minutes.
# 4. **Keep your paper visible on your desk. Don't change it. We will come back to this.**
#
# ---
#
# *Write your recommendation on paper. Don't change it. We'll come back to this.*
#
# ---

# %% [markdown]
# ---
# ## Comparison Thinking -- Deep Dive
#
# In Chapter 1, we introduced Comparison Thinking: any finding needs a
# comparison class. "Conversion is 2%" means nothing without a baseline.
#
# Now we go deeper. What makes a comparison *valid*?
#
# - **Treatment vs. control** -- what would have happened if we did nothing?
# - **Confounders** -- what other variables changed at the same time?
# - **Randomization** -- the gold standard for eliminating confounders
#
# The best comparison framework in marketing is the A/B test. But you
# usually can't run one -- you can't randomly turn off paid ads for half
# your customers (well, eBay did, and look what they found).
#
# When you can't A/B test: before/after with controls, matched markets,
# holdout regions.
#
# ### Bing's $100 million lesson
#
# Microsoft's Bing ran a controlled experiment testing a change to their
# ad headline display. The experiment was not expected to have a significant
# effect -- it was a minor UI change. But the results showed a **12% increase
# in revenue per search**. At Bing's scale, that translated to over
# **$100 million in annual revenue**.
#
# One line of code. One A/B test. $100 million per year.
#
# The finding came from a controlled A/B test. Without the test, the change
# might never have been made. Bing now runs thousands of controlled experiments
# per year, and **most of them produce null or negative results**. The few
# that work more than pay for the testing infrastructure.
#
# *"The $100 million finding was one test out of thousands. Most tests fail.
# That's not a bug -- that's comparison thinking working correctly. Most
# ideas don't work. The test tells you which ones do."*
#
# **Source:** Kohavi & Thomke (2017). "The Surprising Power of Online
# Experiments." *Harvard Business Review*.
# [HBR Article](https://hbr.org/2017/09/the-surprising-power-of-online-experiments)

# %% [markdown]
# ---
# ## Interrogating the Suspects: Five Attribution Models
#
# A customer doesn't just click one ad and buy. They see a social post,
# read a blog, click a paid ad, then convert. Who gets credit?
#
# Think of each attribution model as a different way of interrogating
# the suspects. Each one tells a different story about who is responsible.
# Our job is to figure out which story is closest to the truth.
#
# We'll run 5 models on the **same dataset**:
#
# | Model | Interrogation style | What it asks |
# |---|---|---|
# | **Last-click** | "Who was last seen at the scene?" | Which channel closed the deal? |
# | **First-click** | "Who started this whole thing?" | Which channel created the opportunity? |
# | **Linear** | "Everyone in the room is equally guilty" | Which channels were present? |
# | **Time-decay** | "The most recent suspect is most suspicious" | Which channels were most recent? |
# | **Markov chain** | "What happens if we remove each suspect?" | Which channels are structurally necessary? |
#
# Same data. Same customer journeys. Five different verdicts.

# %% Prepare journey data for MAM
# MAM expects: DataFrame with journey path strings and conversion flags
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
# ---
# ## Suspect #1: Last-Click Attribution
#
# *"Who was last seen at the scene of the crime?"*
#
# Last-click gives 100% of the credit to the last touchpoint before
# conversion. It's the default in most marketing dashboards. It's also
# the model that told eBay their paid search was their best channel.

# %% Run last-click attribution
mam = MAM(
    journeys,
    journey_with_conv_col="path",
    journey_with_conv_flag_col="conversion"
)

last_click_results = mam.attribution_last_click()
print("Suspect #1 -- Last-Click Attribution:")
print(last_click_results.to_string())

# %% [markdown]
# Last-click tells a simple story: the closer to the close, the more
# credit you get. Paid search looks like the star performer. But a good
# detective knows the last person at the scene isn't always the killer.

# %% [markdown]
# ---
# ## Suspect #2: First-Click Attribution
#
# *"Who started this whole thing?"*
#
# First-click gives 100% of the credit to the first touchpoint in
# the journey. It answers a different question: who created the
# opportunity in the first place?

# %% Run first-click attribution
first_click_results = mam.attribution_first_click()
print("Suspect #2 -- First-Click Attribution:")
print(first_click_results.to_string())

# %% [markdown]
# Notice how the story shifts. Channels that introduce customers to
# the brand -- organic search, social media -- suddenly look much
# more important. Paid search drops. The suspect list is reshuffling.

# %% [markdown]
# ---
# ## Suspect #3: Linear Attribution
#
# *"Everyone in the room is equally guilty."*
#
# Linear attribution splits credit evenly across all touchpoints
# in the journey. It's the "I can't decide, so everyone gets a
# participation trophy" approach.

# %% Run linear attribution
linear_results = mam.attribution_linear()
print("Suspect #3 -- Linear Attribution:")
print(linear_results.to_string())

# %% [markdown]
# Linear feels fair, but fairness isn't accuracy. Not all touchpoints
# contribute equally. The first ad that introduced you to a brand is
# not the same as the third email reminder you ignored.

# %% [markdown]
# ---
# ## Suspect #4: Time-Decay Attribution
#
# *"The most recent suspect is the most suspicious."*
#
# Time-decay gives more credit to touchpoints closer to the conversion
# event. The intuition: recent interactions are more influential than
# early ones. It's last-click's more sophisticated cousin.

# %% Run time-decay attribution
time_decay_results = mam.attribution_time_decay(decay_over_time=0.6, frequency=7)
print("Suspect #4 -- Time-Decay Attribution:")
print(time_decay_results.to_string())

# %% [markdown]
# Time-decay is more nuanced than last-click, but it still has a
# bias toward closers over creators. It assumes recent = important.
# That's often true for direct response -- but is it true for
# brand-building channels that plant seeds weeks before conversion?

# %% [markdown]
# ---
# ## Suspect #5: Markov Chain Attribution
#
# *"What happens if we remove each suspect entirely?"*
#
# This is the detective's real tool. The Markov chain model doesn't
# ask "who was there?" It asks: **"What happens to total conversions
# if we remove this channel from every single journey?"**
#
# This is the removal effect. A channel with a high Markov share
# causes a large drop in conversions when removed from all paths.
# It measures structural necessity -- not just presence.
#
# This is where the detective realizes the obvious suspect has
# an accomplice. Or that the obvious suspect isn't the real culprit at all.

# %% Run Markov chain attribution
markov_results = mam.attribution_markov(sim=False)
print("Suspect #5 -- Markov Chain Attribution (Removal Effect):")
print(markov_results.to_string())

# %% [markdown]
# ---
# ## The Lineup: All Five Suspects Side by Side
#
# Now we put all five attribution models next to each other.
# Same data. Same journeys. Five different verdicts.

# %% Build the comparison table
results = mam.group_by_channels_models
results_pct = results.div(results.sum()) * 100
results_pct = results_pct.round(1)

print("\n=== Channel Attribution Share (%) by Model ===\n")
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
    title="The Lineup: Channel Attribution Share (%) -- 5 Models, Same Data, Different Verdicts",
    xaxis_title="Channel",
    yaxis_title="Attribution Share (%)",
    height=500,
    legend_title="Attribution Model"
)
fig.show()

# %% [markdown]
# ---
# ## The Reveal: Look at What You Wrote
#
# Remember your budget allocation from 15 minutes ago? The one you
# wrote on paper? Take it out now.
#
# **Look at what you wrote. How much did the story change?**
#
# Most of you gave Paid Search 35-50% of the budget, because that's
# what last-click said it deserved. You gave Organic Search 15-20%
# or less.
#
# Now look at the Markov model. What does it say about Organic Search?

# %% Show the Markov removal effect -- the smoking gun
markov_col = [c for c in results_pct.columns if "markov" in c.lower()][0]
print("\n=== Markov Attribution Share (Structural Necessity) ===\n")
markov_sorted = results_pct[[markov_col]].sort_values(markov_col, ascending=False)
print(markov_sorted.to_string())

# %% [markdown]
# The Markov model says Organic Search is one of the most structurally
# important channels in the entire funnel. Remove it, and conversions
# collapse -- because organic created the intent that fed every other
# channel downstream.
#
# **If you had followed your original allocation, you would have cut
# the channel that makes all the other channels work.**
#
# This is not a data problem. You had all the data. This is a
# **framework problem**. The wrong model gave you the wrong answer
# with perfect confidence.
#
# This is exactly what happened to eBay. This is exactly what happened
# to P&G. The ads were taking credit for conversions that would have
# happened anyway. The attribution model lied.

# %% Visualize: how each channel's share changes across models
fig2 = go.Figure()

for channel in channels:
    fig2.add_trace(go.Scatter(
        x=models,
        y=[results_pct.loc[channel, m] for m in models],
        mode="lines+markers",
        name=channel,
        line=dict(width=2),
        marker=dict(size=8)
    ))

fig2.update_layout(
    title="How Each Channel's Story Changes Depending on Who You Ask",
    xaxis_title="Attribution Model (the 'Interrogator')",
    yaxis_title="Attribution Share (%)",
    height=500,
    legend_title="Channel"
)
fig2.show()

# %% Find the channel with the biggest shift between last-click and Markov
last_click_col = [c for c in results_pct.columns if "last" in c.lower()][0]
shift = (results_pct[markov_col] - results_pct[last_click_col]).abs()
biggest_shift_channel = shift.idxmax()
biggest_shift_value = shift.max()

print(f"\n=== The Biggest Shift ===")
print(f"\nChannel with the largest change between Last-Click and Markov: {biggest_shift_channel}")
print(f"Shift: {biggest_shift_value:.1f} percentage points")
print(f"\n  Last-Click share: {results_pct.loc[biggest_shift_channel, last_click_col]:.1f}%")
print(f"  Markov share:     {results_pct.loc[biggest_shift_channel, markov_col]:.1f}%")
print(f"\nThis is the channel your last-click dashboard got most wrong.")

# %% [markdown]
# ---
# ## What Each Model Really Tells You
#
# Each attribution model answers a different business question.
# The mistake is not using the wrong model -- it's not knowing
# which question you're asking.
#
# | Model | Question it answers | When to use it |
# |---|---|---|
# | Last-click | Which channel closed the deal? | Short-term campaign performance |
# | First-click | Which channel created the opportunity? | Brand awareness measurement |
# | Linear | Which channels were present? | General channel inventory |
# | Time-decay | Which channels were most recent? | Direct response campaigns |
# | Markov | Which channels are structurally necessary? | **Budget allocation decisions** |
#
# The CFO asked: "Should we cut organic and double paid?"
# That's a budget allocation question. The right model is Markov.
# Last-click was the wrong tool for the job -- and it nearly
# killed the pipeline.

# %% [markdown]
# ---
# ## The Bigger Picture: Why This Keeps Happening
#
# eBay spent millions on paid search, turned it off, nothing happened.
# P&G cut $200 million in digital ads, sales were unaffected.
# Both dashboards said "everything is fine."
#
# Bing found that one line of code -- a minor headline change --
# was worth $100 million per year. But only because they ran a
# controlled A/B test. Without the test, no one would have known.
#
# The pattern is always the same:
#
# 1. The default attribution model (last-click) tells a flattering
#    story about the most visible, most expensive channels
# 2. Companies allocate budget based on that story
# 3. When someone finally runs a proper test, the truth is devastating
#
# Attribution models are not neutral. They are a **choice of lens**.
# The lens you choose determines what you see. And what you see
# determines where the money goes.

# %% [markdown]
# ---
# ## Segment 2 Reflection
#
# *"This is why eBay found their paid search was worthless. This is why
# P&G cut $200 million and nothing happened. The ads were taking credit
# for conversions that would have happened anyway. The attribution model
# told them the ads were working. A better attribution model -- or better
# yet, a controlled experiment -- told them the truth."*
#
# You now have two tools: **Problem Decomposition** (find where) and
# **Attribution** (find who deserves credit). But there's one more trap
# waiting -- the most dangerous one.
#
# *"Look at your paper one more time. That gap between what you wrote
# and what the Markov model shows -- that's the cost of using the
# wrong framework. In real companies, that gap is measured in millions."*

# %% [markdown]
# ---
# ## Lab Exercise (20 min)
#
# **Your task:**
#
# 1. Using the `results_pct` table computed above, find the channel whose
#    attribution share changes the MOST between last-click and Markov.
#    (We did this above -- now do it yourself to confirm.)
#
# 2. Build a **revised budget allocation** for the same $500K budget,
#    this time using Markov shares as your guide. Compare it to what
#    you originally wrote on paper.
#
# 3. Write one sentence: *"I would recommend [action] because
#    [attribution evidence]."*
#
# **Starting point:** `results_pct` table and `mam` object are already
# computed above.
#
# **Expected output:**
# - The channel with the biggest last-click vs. Markov shift
# - A revised $500K allocation table (5 channels, must sum to $500K)
# - One recommendation sentence with attribution evidence
#
# **Bonus:** Calculate how much money your original (last-click-based)
# allocation would have over-invested in the wrong channel compared
# to your revised (Markov-based) allocation.

# %% Lab workspace
# Write your solution here
