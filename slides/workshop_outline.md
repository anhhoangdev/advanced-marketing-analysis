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
- Organic Search share: lowest in last-click, highest in Markov share

**Slide 18 — The Reveal**
- [Show: Markov attribution share table]
- Organic has high structural necessity — removing it collapses paid conversions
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
