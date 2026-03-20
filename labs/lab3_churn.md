# Lab 3: Cracking the Alibi (15 min)

> *"Everyone says it's engagement. Your predecessor tried push notifications. Churn got worse. Something doesn't add up."*

**Paired with:** Segment 3 notebook `03_segment3_churn.ipynb`, lab workspace cell at the bottom.

---

## The Case File

The product team insists: "Users who log in daily don't churn. Users who log in weekly do. Solution: push notifications." Your predecessor tried it six months ago. Churn didn't budge. You've been brought in to figure out why.

Your theory: engagement is an alibi, not a motive. Something structural is driving churn, and engagement is just a symptom. Time to check the alibi against the evidence.

`KaplanMeierFitter` is already imported. The data is loaded as `df`.

---

## Your Investigation

**Step 1:** Build two survival curves to test the alibi.

If engagement is the real driver, survival curves should look similar across contract types (because engagement would be the independent variable). If they don't — if contract type alone explains the divergence — then engagement is a red herring.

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
    title="Evidence Check: Does the Alibi Hold?",
    xaxis_title="Tenure (months)",
    yaxis_title="Probability of Remaining a Customer",
    yaxis=dict(tickformat=".0%")
)
fig.show()
```

**Step 2:** Read the evidence.

```python
# Your findings:
divergence_month = None  # At which month is the gap largest?
alibi_holds = None       # True or False: does engagement explain the difference?
```

**Step 3:** Write your report to the product team.

```python
recommendation = "???"  # "I would tell the product team to investigate [X] because [evidence]"
print(f"Case finding: {recommendation}")
```

---

## Expected Output

Two survival curves on the same plot + one-sentence recommendation to the product team.

Your recommendation should answer: Is the "engagement drives retention" story true, or is something structural happening? What would you investigate next?

---

## The Reveal (instructor-led)

The instructor shows the **BERTopic churn reason clusters** — the suspects' own words, split by contract type.

**Watch for:**
- Month-to-month churners say: **price** and **competitor offers**
- Annual churners say: **service issues** and **feature gaps**

Same crime (churn). Same symptom (low engagement before leaving). **Completely different motives.**

**The detective's lesson:** Month-to-month customers aren't leaving because they're disengaged — they're leaving because they never committed in the first place. Annual customers who leave have a different problem entirely: the product failed them.

Push notifications treat both groups the same. A detective never solves two different crimes with one theory.

> *"Groove figured this out the hard way. Their sub-2-minute session users weren't 'disengaged' — they never found the feature that made the product valuable. The fix wasn't push notifications. It was onboarding redesign. Retention improved 40%."*
>
> *"Your predecessor's push notification campaign failed because they treated a correlation like a cause. Now you know why."*
