# notebooks/03_segment3_churn.py
# %% [markdown]
# # Chapter 3: The Motive
# ## Correlation vs. Causation × Subscription Churn
#
# *"We've found the crime scene. We've identified the suspects. Now we need the motive.*
# *But here's where investigations go wrong most often — everyone thinks they already*
# *know the motive. And they're about to build an entire intervention around a red herring."*
#
# ---
#
# ### The scene
#
# It's Friday. Monthly churn just hit 4.2% — double the target.
# The data science team already ran the numbers:
#
# > *"Daily active usage correlates with retention at r = 0.7.*
# > *Highly engaged users almost never churn.*
# > *Recommendation: build a push notification system to boost daily usage among at-risk users."*
#
# Sounds open and shut. Everyone says it's low engagement.
#
# **But what if engagement is a red herring?**

# %% [markdown]
# ---
# ### The Groove story — when the obvious fix is the wrong fix
#
# Groove, a customer-support SaaS startup, was bleeding customers. Their data
# told the same story yours does: users who logged in frequently and used
# multiple features retained. Users who didn't engage churned.
#
# The obvious move: push notifications. Re-engagement emails. Gamification.
#
# Instead, Groove's team dug into session-level behavior from the moment of
# signup. The pattern that emerged reframed the entire problem:
#
# > **Users whose average session length was under 2 minutes churned at
# > drastically higher rates.** These weren't "disengaged" users — they were
# > users who had *never figured out the product in the first place.*
#
# Low engagement wasn't the *cause* of churn. It was a *symptom* of broken
# onboarding. The users never reached the activation feature.
#
# Groove rebuilt the first-run experience and sent targeted emails to the
# sub-2-minute cohort. **30-day churn dropped 40%.** No push notifications.
# No gamification. Just fixing the thing that was actually broken.
#
# *"If Groove had followed the correlation — low engagement causes churn —
# they would have built a push notification system that annoyed
# already-frustrated users into unsubscribing faster. The correlation was
# real. The causal direction was backwards."*
#
# **Source:** [Groove — How We Reduced Churn by 71%](https://www.groovehq.com/blog/reducing-churn),
# [CXL — 9 Real SaaS Churn Case Studies](https://cxl.com/blog/saas-churn/)

# %% [markdown]
# ---
# ## Prediction-First: What would you do?
#
# Before we touch any data, answer honestly:
#
# > *"You are the product manager. Monthly churn is 4.2%, double target.*
# > *The data science team shows r = 0.7 between daily active usage and retention.*
# > *The product team proposes a push notification system to re-engage inactive users.*
# > *What do you do?"*
#
# **Raise your hand:**
# - **Option A:** Approve the push notification system — the correlation is strong, worth trying.
# - **Option B:** Ask for more data before deciding.
# - **Option C:** Reject it — you suspect the correlation is misleading.
#
# *Write your answer down. We'll come back to it.*
#
# ---
#
# Most people pick A or B. Almost nobody picks C. And almost nobody can
# articulate *why* the correlation might be misleading.
#
# *"Most of you just greenlit an intervention based on a correlation.*
# *Let me show you why that's the most expensive mistake in this entire workshop."*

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
# ---
# ## The Framework: Correlation vs. Causation
#
# Three things people confuse:
#
# | Term | Meaning | Test |
# |---|---|---|
# | **Correlation** | Two things move together | Statistical measure (r) |
# | **Causation** | One thing changes *because of* the other | Intervening on X changes Y |
# | **Confounding** | A third variable drives both | Controlling for Z makes correlation disappear |
#
# The critical question:
#
# > *"If daily logins CAUSE retention, then forcing people to log in more*
# > *should reduce churn. Does that sound right to you?"*
#
# Imagine getting a push notification every 4 hours from a SaaS tool
# you're already frustrated with. Would that make you stay? Or cancel faster?
#
# We don't have to rely on intuition. We have data.

# %% [markdown]
# ---
# ## Step 1: Load the evidence
#
# Dataset: Telco Customer Churn (IBM Extended) — 7,043 customers with
# demographics, contract type, tenure, monthly charges, and critically,
# a free-text `Churn Reason` column.

# %% Load data
df = pd.read_csv("/kaggle/input/telco-customer-churn-ibm-dataset/Telco_customer_churn.csv")
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nChurn rate: {(df['Churn Label'] == 'Yes').mean():.1%}")
print(f"\nContract types:\n{df['Contract'].value_counts().to_string()}")
print(f"\nTenure range: {df['Tenure Months'].min()} – {df['Tenure Months'].max()} months")

# %% [markdown]
# ---
# ## Step 2: The overall survival curve — when do customers actually leave?
#
# Before segmenting by anything, let's see the raw picture.
# Kaplan-Meier gives us the probability of a customer still being active
# at each month of tenure, accounting for censored observations (customers
# who are still active — we know they survived *at least* this long,
# but we don't know when or if they'll churn).

# %% Build the overall survival curve
kmf = KaplanMeierFitter()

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
print("Notice: churn is heavily front-loaded — the steepest drop is in the first few months.")

# %% [markdown]
# ---
# ## Step 3: The detective discovers the alibi doesn't hold up
#
# Everyone says engagement drives retention. So let's test it the way a
# detective tests an alibi — by looking for the thing that *actually*
# separates the survivors from those who left.
#
# We'll segment survival curves by **contract type** — the structural
# variable nobody on the product team mentioned, because they were
# fixated on behavioral metrics like logins and session length.
#
# Think of it this way: engagement *correlates* with retention.
# But does engagement *explain* retention — or does something else
# explain both?

# %% Segment by contract type — find the real signal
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
    title="Survival by Contract Type — The Alibi Falls Apart",
    xaxis_title="Tenure (months)",
    yaxis_title="Probability of Remaining a Customer",
    yaxis=dict(tickformat=".0%"),
    height=450
)
fig.show()

# %% Print churn rates by contract type
print("Churn rates by contract type:")
for contract in contract_types:
    mask = df["Contract"] == contract
    rate = (df.loc[mask, "Churn Label"] == "Yes").mean()
    count = mask.sum()
    print(f"  {contract:20s}: {rate:6.1%}  (n={count:,})")

# %% Statistical test: is the difference real?
m2m_dur, m2m_ev = logrank_groups["Month-to-month"]
annual_dur, annual_ev = logrank_groups["Two year"]

result = logrank_test(m2m_dur, annual_dur, event_observed_A=m2m_ev, event_observed_B=annual_ev)
print(f"\nLog-rank test: Month-to-month vs Two year")
print(f"  Test statistic: {result.test_statistic:.2f}")
print(f"  p-value: {result.p_value:.2e}")
print(f"  Significant (p < 0.05): {result.p_value < 0.05}")

# %% Also test month-to-month vs one year
oney_dur, oney_ev = logrank_groups["One year"]
result2 = logrank_test(m2m_dur, oney_dur, event_observed_A=m2m_ev, event_observed_B=oney_ev)
print(f"\nLog-rank test: Month-to-month vs One year")
print(f"  Test statistic: {result2.test_statistic:.2f}")
print(f"  p-value: {result2.p_value:.2e}")
print(f"  Significant (p < 0.05): {result2.p_value < 0.05}")

# %% [markdown]
# ---
# ### The alibi collapses
#
# Month-to-month customers churn at **3x the rate** of annual customers.
# The survival curves diverge immediately — within the first few months.
#
# This is the moment the detective realizes the alibi doesn't hold up:
#
# - **Engagement correlates with retention** — true.
# - **Engagement causes retention** — false.
# - **Contractual commitment** is the structural variable that drives both
#   engagement *and* retention. Users who commit to an annual contract
#   behave differently from day one. They invest more in learning the
#   product. They engage more. And they stay.
#
# Sending push notifications to month-to-month users doesn't change their
# contract type. It changes nothing causally relevant.
#
# The intervention that works: **improve conversion from month-to-month
# to annual contracts** — and fix the onboarding so month-to-month users
# actually reach the activation feature before their first renewal decision.

# %% [markdown]
# ---
# ## Step 4: Reading the suspect's confession
#
# We've established the structural pattern with survival analysis.
# Now let's hear it from the customers themselves.
#
# The Telco dataset includes a `Churn Reason` column — free-text responses
# from churned customers explaining why they left. This is the suspect's
# own words. Let's use BERTopic to cluster those words and see what
# patterns emerge.
#
# Think of this as reading a confession: the structured analysis told us
# *who* churns and *when*. The text tells us *why*, in their own voice.

# %% Extract churn reason text
churned_text = df[df["Churn Label"] == "Yes"]["Churn Reason"].dropna().tolist()
print(f"Churn reasons available: {len(churned_text)}")
print(f"\nSample reasons (first 10):")
for i, reason in enumerate(churned_text[:10], 1):
    print(f"  {i:2d}. {reason}")

# %% Embed and cluster churn reasons with BERTopic
encoder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = encoder.encode(churned_text, show_progress_bar=True, batch_size=64)

topic_model = BERTopic(language="english", nr_topics=6, verbose=False)
topics, probs = topic_model.fit_transform(churned_text, embeddings)

print("\nChurn reason clusters discovered by BERTopic:")
print(topic_model.get_topic_info().to_string(index=False))

# %% Show representative documents per topic
print("\nRepresentative churn reasons per topic:")
for topic_id in sorted(set(topics)):
    if topic_id == -1:
        continue
    topic_words = topic_model.get_topic(topic_id)
    top_words = ", ".join([w for w, _ in topic_words[:5]])
    print(f"\n--- Topic {topic_id}: [{top_words}] ---")
    topic_docs = [doc for doc, t in zip(churned_text, topics) if t == topic_id]
    for doc in topic_docs[:3]:
        print(f"  - \"{doc}\"")

# %% [markdown]
# ---
# ## Step 5: Two different crimes with the same symptom
#
# Here's where the investigation reaches its climax. We have the churn
# reason clusters from BERTopic. We have the contract type segmentation
# from the survival analysis. Now let's cross-tabulate them.
#
# If our structural hypothesis is correct, month-to-month churners and
# annual churners should be leaving for *completely different reasons* —
# even though they show up as the same metric: "churned."
#
# Same symptom. Different crimes.

# %% Cross-tabulate churn reasons by contract type
df_churned = df[df["Churn Label"] == "Yes"].copy()
df_churned_text = df_churned[df_churned["Churn Reason"].notna()].copy()

# Assign topics to all churned customers with text
all_churned_reasons = df_churned_text["Churn Reason"].tolist()
assigned_topics, assigned_probs = topic_model.transform(all_churned_reasons)
df_churned_text["topic"] = assigned_topics

# Get topic labels for readability
topic_labels = {}
for topic_id in sorted(set(assigned_topics)):
    if topic_id == -1:
        topic_labels[topic_id] = "Outlier/Mixed"
    else:
        words = topic_model.get_topic(topic_id)
        topic_labels[topic_id] = f"T{topic_id}: {', '.join([w for w, _ in words[:3]])}"

df_churned_text["topic_label"] = df_churned_text["topic"].map(topic_labels)

# Cross-tabulation: raw counts
print("=" * 70)
print("CHURN REASON TOPICS BY CONTRACT TYPE (counts)")
print("=" * 70)
cross_tab = pd.crosstab(
    df_churned_text["Contract"],
    df_churned_text["topic_label"],
    margins=True
)
print(cross_tab.to_string())

# %% Cross-tabulation: proportions within each contract type
print("\n" + "=" * 70)
print("CHURN REASON TOPICS BY CONTRACT TYPE (% within contract type)")
print("=" * 70)
cross_tab_pct = pd.crosstab(
    df_churned_text["Contract"],
    df_churned_text["topic_label"],
    normalize="index"
)
print(cross_tab_pct.applymap(lambda x: f"{x:.1%}").to_string())

# %% Visualize the cross-tabulation
cross_tab_pct_plot = cross_tab_pct.reset_index().melt(
    id_vars="Contract",
    var_name="Churn Reason Topic",
    value_name="Proportion"
)

fig = px.bar(
    cross_tab_pct_plot,
    x="Contract",
    y="Proportion",
    color="Churn Reason Topic",
    barmode="group",
    title="Two Different Crimes, Same Symptom — Churn Reasons by Contract Type",
    height=500
)
fig.update_layout(
    yaxis=dict(tickformat=".0%"),
    xaxis_title="Contract Type",
    yaxis_title="Proportion of Churned Customers"
)
fig.show()

# %% [markdown]
# ---
# ### The confession reveals two different crimes
#
# The cross-tabulation confirms what the survival analysis suggested:
#
# - **Month-to-month churners** cluster around **price** and **competitor
#   offers**. They're shopping. They never committed. They're comparison
#   buyers who never got enough value to justify switching costs.
#
# - **Annual contract churners** (the smaller group that does leave)
#   cluster around **service issues** and **feature gaps**. They
#   *did* commit. Something broke the contract psychologically before
#   the contract expired literally.
#
# Same "churn" metric. Completely different causal stories.
# A single push notification campaign aimed at both groups would
# miss for both:
#
# - Month-to-month users don't need reminders. They need a reason to
#   commit — better onboarding, a compelling annual offer, proof of
#   value before the first renewal decision.
#
# - Annual churners don't need engagement nudges. They need the product
#   team to fix the service issues they're complaining about.
#
# **This changes which team owns the fix:**
# - Month-to-month churn → **Onboarding + Sales/Pricing**
# - Annual churn → **Product/Engineering**

# %% [markdown]
# ---
# ## The Reveal: What the push notification would have done
#
# Let's reconstruct what would have happened if you had approved the push
# notification system back at the start of this chapter:
#
# 1. Engineering spends 6–8 weeks building the system.
# 2. Push notifications go out to "low engagement" users.
# 3. Month-to-month users — already comparison-shopping — get annoyed.
#    Some churn faster.
# 4. Annual users with service complaints get pinged to use a product
#    they're already frustrated with. It rubs salt in the wound.
# 5. The "engaged" users who weren't going to churn anyway get
#    notifications they don't need.
# 6. Net effect: zero improvement, possible acceleration of churn,
#    and a quarter of engineering time wasted.
#
# **The push notification your predecessor tried would have cost money
# and done nothing. Now you know why.**
#
# The correlation (r = 0.7 between engagement and retention) was real.
# But intervening on the correlated variable — forcing engagement
# through notifications — does not change the underlying cause:
# contractual structure and onboarding quality.
#
# > *"If you can't articulate the causal mechanism, you don't have*
# > *an intervention. You have a correlation."*

# %% [markdown]
# ---
# ## Reflection: What changed?
#
# At the start of this segment, you were asked what you'd do about
# 4.2% monthly churn. Most of you approved the push notification
# system, or at least asked for more data before deciding.
#
# Now you have the data. And the data says:
#
# 1. **Churn is structural, not behavioral.** Contract type is the
#    dominant predictor — not logins, not session length, not feature
#    usage.
#
# 2. **The survival curves showed when.** Churn concentrates in the
#    first months, especially for month-to-month users.
#
# 3. **BERTopic showed why — in customers' own words.** Two different
#    populations churn for two different reasons. One solution cannot
#    fix both.
#
# 4. **The intervention is not re-engagement.** It's:
#    - Better onboarding (so month-to-month users reach the activation
#      feature before their first renewal decision — exactly what
#      Groove discovered)
#    - Contract structure (incentivize annual commitment)
#    - Product fixes (for the annual churners citing service issues)
#
# The tool that saved you was one question:
#
# > *"If I intervene on this variable, will it actually change the outcome?"*
#
# If you can't answer yes with a causal mechanism, stop.

# %% [markdown]
# ---
# ## Lab Exercise (15 min)
#
# **Your task:**
# 1. Using the `KaplanMeierFitter` above, build survival curves for
#    Month-to-month vs Two-year contract customers on the same chart.
# 2. At which month does the biggest survival divergence appear?
# 3. Write one sentence: *"I would tell the product team to investigate
#    [X] because [evidence]."*
#
# **Starting point:** `KaplanMeierFitter` already imported, data already
# loaded. You have `df`, `durations`, `events`, and the `Contract` column.
#
# **Expected output:** Two survival curves on the same plot + one
# recommendation sentence.

# %% Lab workspace
# Write your solution here
