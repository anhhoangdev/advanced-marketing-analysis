# notebooks/01_segment1_funnel.py
# %% [markdown]
# # Chapter 1: The Crime Scene
#
# *Monday morning. You walk into the office. The Slack channel is on fire.*
#
# The VP of Product posted at 7:14 AM: **"Conversion dropped 20% last month. What happened?"**
#
# The head of product says it's a traffic problem. The head of marketing says the campaigns
# are fine. The CEO wants answers by end of day. Everyone has a theory.
# Nobody has looked at the data.
#
# You pull up two files: October and November. 4.6 million real e-commerce events
# from the REES46 Multi-Category Store dataset. Somewhere in these events is the
# answer — but only if you know how to look.
#
# **Your job is not to guess. Your job is to investigate.**

# %% [markdown]
# ---
# ## The Case File
#
# Before we open the evidence, let me tell you about two companies that had plenty
# of data and still got it catastrophically wrong.
#
# **Booking.com** runs more than 25,000 controlled experiments per year — more than
# almost any company on earth. One of their findings would make most marketers' heads
# spin: showing users that a property was *sold out* on certain dates actually
# *increased* bookings for available dates. The intuition says scarcity messaging
# should drive people away. The decomposed data showed it created urgency. This
# finding was invisible in top-line metrics. It only emerged when the team broke the
# funnel apart by message type and measured each piece separately.
#
# *(Source: Harvard Business Review — Building a Culture of Experimentation at Booking.com)*
#
# **Etsy** tested infinite scroll on search results — removing pagination to reduce
# friction. The intuition was obvious: less friction, more engagement, more purchases.
# What actually happened? Page views went up (people scrolled more), but add-to-cart
# and purchases went *down*. Infinite scroll increased shallow browsing and killed
# deliberate selection. Etsy reverted the change.
#
# *(Source: Dan McKinley — Design for Continuous Experimentation)*
#
# Both stories have the same lesson: **the obvious answer was wrong, and the only
# way to find the truth was to decompose the problem into stages and measure each
# one.** That is exactly what we are about to do with our crime scene.

# %% [markdown]
# ---
# ## The First Rule of the Investigation
#
# Before we touch a single line of data, I want you to commit to a hypothesis.
# Detectives do this. Scientists do this. It keeps you honest.
#
# **Here is the scenario:** Conversion dropped 20% from October to November.
# The funnel has four stages:
#
# ```
# Session Started --> Product Viewed --> Added to Cart --> Purchased
# ```
#
# ### Before looking at data, which funnel stage do you think dropped?
#
# **Raise your hand for your answer:**
#
# - *"Raise your hand if you think the drop is in **traffic** — fewer people arriving at the site."*
# - *"Raise your hand if you think it's in **product page engagement** — people browse but don't add to cart."*
# - *"Raise your hand if you think it's in **checkout** — people add to cart but don't complete the purchase."*
# - *"Raise your hand if you think it's **spread across all stages equally**."*
#
# Write down your answer. We are coming back to it.
#
# *Notice what just happened: you made a diagnosis without examining the patient.
# That instinct — jumping to a hypothesis before decomposing the problem — is
# exactly the trap we are investigating today.*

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
# ---
# ## Opening the Evidence Bags
#
# A detective does not start by interrogating suspects. A detective starts by
# surveying the crime scene — carefully, systematically, without jumping to
# conclusions.
#
# We have two months of evidence. October is our baseline — the world before
# the drop. November is the crime scene itself. Let's catalogue what we have.
#
# A vibe-coder would do this right now:
#
# > *"Let me run a correlation of everything vs. conversion rate."*
#
# And they would find noise. The data has 30+ columns. Without a structure for
# *where to look*, you explore randomly — like a detective tossing an entire
# apartment looking for a clue they cannot describe.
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
# ---
# ## Dusting for Prints: Building the Funnel
#
# We break "conversion dropped" into stages. Each stage has a conversion rate.
# We find *where* the drop occurs before we ever ask *why*.
#
# ```
# Session Started --> Product Viewed --> Added to Cart --> Purchased
# ```
#
# Think of it as walking the crime scene room by room, checking each one
# for disturbance, instead of randomly rifling through drawers.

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

# %% [markdown]
# ---
# ## The Chalk Outline: Laying the Funnels Side by Side
#
# Now we lay October and November next to each other — the before and the after.
# This is how a detective compares a photograph of the room before the crime
# to the room after. You are looking for what moved, what is missing,
# what changed.
#
# **A single funnel is an anecdote. Two funnels is a comparison.**
# Without October as a baseline, November's numbers are meaningless. This
# is Comparison Thinking — the second tool in your detective kit.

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
# ---
# ## Narrowing the Suspect List
#
# The funnels are on the wall. Now we zoom in. Which stage shows the biggest
# relative drop from October to November?
#
# This is the moment in the investigation where you stop saying "something
# bad happened" and start saying "something bad happened *right here*."
#
# Remember your prediction from a few minutes ago? Let's see how your
# instinct holds up against the evidence.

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
# ---
# ## The Reveal
#
# **Look back at the whiteboard. How many of you guessed checkout?**
#
# Almost none of you did. And that is not because you are bad analysts. It is
# because the instinct to guess before decomposing is universal. Most people
# jump to the top of the funnel — traffic, product pages — because those feel
# most visible and most controllable.
#
# But checkout is where friction accumulates silently: payment processing hiccups,
# shipping costs revealed too late, forced account creation, mobile UX breaking
# on a specific device. Traffic and product engagement tend to drift gradually.
# Checkout breaks suddenly.
#
# The framework that found it was not sophisticated. It was structured:
# **funnel, then segment, then compare.** That is Problem Decomposition.
#
# Remember Booking.com — the sold-out property that *increased* bookings? That
# finding was invisible in top-line metrics. It only appeared when they decomposed
# by message type. Remember Etsy — infinite scroll that *decreased* purchases?
# Only visible when they decomposed engagement into shallow browsing vs. deliberate
# selection.
#
# **The pattern is always the same: the answer hides inside a stage that intuition
# skips over.**

# %% [markdown]
# ---
# ## Checking the Witness Statements
#
# Every good detective corroborates physical evidence with witness testimony.
# We have found *where* the drop happened using structured funnel analysis.
# Now we check whether the qualitative signal — customer reviews — tells
# the same story.
#
# We use the Women's E-Commerce Clothing Reviews dataset as a stand-in for
# store reviews from the same period. In a real investigation, these would be
# support tickets and reviews filed during the conversion drop.
#
# **The question for our witnesses:** Can BERTopic find a cluster of complaints
# related to checkout difficulty, mobile issues, or ordering friction?
#
# This is not the detective work. This is the corroboration. The funnel told
# us where to look. The text tells us whether the witnesses agree.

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
# ---
# ## Reading the Witness Statements
#
# Scan the topic clusters above. You are looking for testimony that
# corroborates the physical evidence — the funnel breakdown we already found.
#
# **Look for any cluster whose top words relate to:**
# - Sizing / fit issues (a structural product problem — not our crime, but real)
# - Checkout / ordering difficulty (this is what we are hunting)
# - Mobile / app experience (a device-specific breakdown)
#
# **The verdict on the witnesses:**
#
# The text corroborates where the structured analysis already pointed us.
# LLM-based topic modeling without the funnel decomposition first would have
# given us a wall of clusters with no way to know which ones matter. After
# decomposition, we know exactly which clusters to pay attention to — the
# ones that align with the stage where the drop occurred.
#
# This is the correct role for an LLM in an investigation: **corroborating
# witness, not lead detective.** It confirms and adds qualitative detail to
# what the structured analysis already found.

# %% [markdown]
# ---
# ## Closing the Case File
#
# You walked in this morning thinking the conversion drop was a traffic problem.
# The data showed it was concentrated in a specific funnel stage — invisible
# without decomposition. The method that found it was not a fancy model or an
# AI tool. It was structured thinking: **funnel, then segment, then compare.**
#
# That is Problem Decomposition. And it is what you will use every Monday and
# Tuesday of your career as an analyst.
#
# But the investigation is not over. We have found the crime scene. In Chapter 2,
# we go after **the suspects** — and discover that the attribution report
# everyone trusts is lying about who deserves credit.

# %% [markdown]
# ---
# ## Lab Exercise: Your Turn at the Crime Scene (10 min)
#
# You are a junior analyst on the case. The lead detective has shown you the
# method. Now you run it yourself.
#
# **Your task:**
# 1. Using the `build_funnel()` function above, run it on October data only.
# 2. Which single stage has the lowest conversion rate (biggest absolute drop
#    from the prior stage)?
# 3. Write one hypothesis sentence: "I think this stage drops because..."
#
# **Starting point:** The `build_funnel()` function is already loaded from the
# cells above.
#
# **Expected output:** One funnel table + one written hypothesis.
#
# **Debrief:** After you finish, the instructor will show the same analysis on
# November data. Watch what changes — and ask yourself what that tells you
# about relying on a single month of evidence.

# %% Lab workspace — write your code here
# Write your solution here
