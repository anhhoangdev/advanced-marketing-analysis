# Lab 1: The Crime Scene Investigation (10 min)

> *"You're the detective. The CEO wants answers by Friday. The data is on your desk. Find the drop."*

**Paired with:** Segment 1 notebook `01_segment1_funnel.ipynb`, lab workspace cell at the bottom.

---

## The Case File

A major e-commerce store just lost 20% of its conversions in one month. You have October data — the "before" snapshot. Your job: find the exact funnel stage where the bleeding started.

The REES46 October dataset is already loaded in the notebook as `df_oct`. The `build_funnel()` function is ready to use.

---

## Your Investigation

**Step 1:** Run the funnel analysis on October data.

```python
# Already available in the notebook:
funnel_result = build_funnel(df_oct, "October")
print(funnel_result[["stage", "sessions", "conversion_rate"]].to_string(index=False))
```

**Step 2:** Find the stage with the **biggest absolute drop** from the previous stage.

If view→cart drops from 100% to 40%, that's a 60 percentage point drop. Where is the hemorrhage?

**Step 3:** Write your detective's hypothesis.

```python
# Your findings:
biggest_drop_stage = "???"   # Which stage is bleeding out?
hypothesis = "???"           # "I think this stage drops because..."
print(f"Primary crime scene: {biggest_drop_stage}")
print(f"Working hypothesis: {hypothesis}")
```

---

## Expected Output

One funnel table with conversion rates per stage + one written hypothesis sentence.

Think like a detective: you're not just finding a number — you're building a case. Your hypothesis needs to be testable.

---

## The Reveal (instructor-led)

After 10 minutes, the instructor pulls up the November data — **the same analysis, one month later**.

**Watch for:** Does the stage with the biggest drop *change* between October and November?

If the crime scene moved — if the bleeding shifted from one stage to another — that's the real signal. A low conversion rate is a fact. A *change* in the conversion rate is an investigation.

**The detective's lesson:** A single funnel snapshot is a photograph of a crime scene. Two snapshots taken at different times show you what *moved*. Without the comparison, you're staring at a picture. With it, you're following the trail.

> *"This is Comparison Thinking — your first analytical tool. You'll need sharper ones for what comes next."*
