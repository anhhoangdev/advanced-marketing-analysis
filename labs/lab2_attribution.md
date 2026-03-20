# Lab 2: Interrogating the Suspects (20 min)

> *"Five channels. One is taking credit for conversions it didn't cause. Your job: find the fraud."*

**Paired with:** Segment 2 notebook `02_segment2_attribution.ipynb`, lab workspace cell at the bottom.

---

## The Case File

The CFO's attribution report says Paid Search drives 60% of conversions. She wants to cut Organic and double Paid. Before you sign off on that recommendation, you're going to interrogate every channel using two different techniques — and see if their stories match.

The `results_pct` table is already computed in the notebook. It shows channel attribution share (%) across 5 different models — 5 different interrogation methods applied to the same evidence.

---

## Your Investigation

**Step 1:** Find the channel whose story changes the most.

Each attribution model tells a different story about who deserves credit. Your job: find the channel that's been lying the most — the one whose story changes the most between last-click (the naive interrogation) and Markov (the rigorous one).

```python
# Already available in the notebook:
# results_pct — DataFrame: rows = channels, columns = attribution models

# Find the suspect whose story changed the most
last_click_col = [c for c in results_pct.columns if "last" in c.lower()][0]
markov_col = [c for c in results_pct.columns if "markov" in c.lower()][0]

swing = (results_pct[last_click_col] - results_pct[markov_col]).abs()
biggest_swing_channel = swing.idxmax()
print(f"Most unreliable witness: {biggest_swing_channel}")
print(f"Last-click story: {results_pct.loc[biggest_swing_channel, last_click_col]:.1f}%")
print(f"Markov story: {results_pct.loc[biggest_swing_channel, markov_col]:.1f}%")
```

**Step 2:** Compare to the budget recommendation you wrote down earlier.

Remember what you wrote before the Markov reveal? Pull it out. How much did the story change?

**Step 3:** Write your recommendation to the CFO.

```python
# Your verdict:
recommendation = "???"  # "I would recommend [action] because [attribution evidence]"
print(f"Recommendation to CFO: {recommendation}")
```

---

## Expected Output

One row from the comparison table highlighted showing the biggest swing + one recommendation sentence for the marketing team.

Your recommendation should include: (1) what you'd change, (2) which model you're basing it on, and (3) why that model is the right one for this question.

---

## The Reveal (instructor-led)

The instructor shows the **Markov attribution share table** — channels ranked by structural necessity.

**Watch for:** The channel that looked weakest under last-click often has the highest structural importance. Like a silent accomplice — it never gets caught at the scene, but without it, the whole operation falls apart.

**The detective's lesson:** The interrogation technique you choose determines the confession you get. eBay's attribution dashboard said their paid search was their best channel. When they turned it off, nothing happened. The data wasn't wrong — the question was.

> *"Remember: eBay spent millions on ads their customers didn't need. P&G discovered $200M of their digital spend was reaching bots. Both dashboards said everything was fine. The model you choose determines the decision you make."*
