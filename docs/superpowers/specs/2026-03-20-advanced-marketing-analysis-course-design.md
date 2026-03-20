# Advanced Marketing Analysis — 5-Hour Workshop Design Spec

## Overview

**Goal:** Teach students what marketing analysis *actually is* in business — the structured thinking, the gap between intuition and data, and how practitioners make decisions — using three real company scenarios woven into a single detective investigation.

**Audience:** Mixed coders who "vibe code" (goal-driven, intuition-first, not problem-based thinkers). They can code but lack marketing domain knowledge and analytical rigor.

**Format:** Single-day, 5-hour intensive workshop.

**Pedagogical approach:** Story-driven, prediction-based learning. Every concept is preceded by a real company disaster that makes students feel the stakes, a prediction that exposes their wrong intuitions, and a reveal that rewires their thinking. Students encounter the problem before the framework — this creates the "aha moment" when the concept reveals what intuition missed.

**Creative philosophy:** Inspired by Hans Rosling's insight that expert ignorance is systematic and measurable, and that the best way to teach is to first prove to the audience that they are confidently wrong. Every segment follows the emotional arc: Hook (real disaster) → Challenge (students try and fail) → Framework (concept rescues them) → Reveal (data shows truth) → Reflection (what this means for real work).

**Narrative frame:** The entire workshop is structured as a single detective investigation in three chapters. Students are analysts brought in to solve a company's marketing crisis. The three segments are not independent modules — they are escalating layers of the same investigation, each requiring a sharper analytical tool than the last.

---

## Learning Outcomes

By end of workshop, students will:

1. **Understand the thinking** — Given a vague business marketing problem, know how to decompose it into measurable questions and select the right analytical approach
2. **See the gap** — Recognize where goal-driven intuition fails and where structured data analysis changes the decision
3. *(Optional, for those who want more)* **Do the work** — Run a basic analysis end-to-end using real public datasets

---

## Core Concepts (The Spine)

Four analytical concepts thread through all three scenarios:

| Concept | Core definition | Business translation |
|---|---|---|
| **Problem Decomposition** | Breaking a vague, compound problem into isolated, measurable questions | "Conversion dropped" → funnel stages, devices, cohorts, channels — find *where* before asking *why* |
| **Comparison Thinking** | Any claim about an outcome requires a valid comparison class to be meaningful — seeing signal through contrast | Before/after, A/B, control group, segment A vs. B — without a comparison, you have an anecdote |
| **Attribution** | What *actually* caused the outcome — which touchpoints in a journey deserve credit | Last-click vs. Markov chain vs. Shapley — the attribution model you choose changes the business decision |
| **Correlation vs. Causation** | Two things moving together does not mean one drives the other — intervening on a correlate may do nothing | Daily logins correlate with retention; sending push notifications to increase logins does not reduce churn |

---

## Workshop Structure

**Theme:** *"The Case of the Vanishing Conversions — A Marketing Detective Story in Three Acts"*

| Segment | Duration | Concept(s) | Detective Chapter | Scenario |
|---|---|---|---|---|
| Opening | 25 min | The Ignorance Quiz | Briefing Room | All 3 introduced |
| Segment 1 | 65 min | Problem Decomposition + Comparison Thinking (intro) | Chapter 1: "The Crime Scene" | E-commerce conversion drop |
| Segment 2 | 110 min | Attribution + Comparison Thinking (deep) | Chapter 2: "The Suspects" | SaaS channel ROI |
| Segment 3 | 75 min | Correlation vs. Causation | Chapter 3: "The Motive" | Subscription churn |
| Closing | 25 min | Practitioner's Toolkit | Case Closed | Synthesis |
| **Total** | **300 min (5h)** | | | |

**Note on Comparison Thinking:** It is introduced lightly in Segment 1 (Oct vs. Nov dataset comparison) and deepened in Segment 2, where the attribution model comparison *is* the central demonstration of why the comparison framework you choose changes everything. This avoids cramming two equally-weighted concepts into a single segment.

**Each segment follows the same emotional arc:**
1. **Hook** — A real company disaster with real dollar losses opens the segment. Students feel the stakes.
2. **Challenge** — Students make a prediction or attempt a solution using their intuition. Their answers are recorded visibly.
3. **Framework** — The analytical concept is introduced as the tool that would have prevented the disaster.
4. **Reveal** — Data analysis shows what intuition missed. Students compare to their earlier predictions.
5. **Reflection** — "What does this change about how you'd approach this at your job on Monday?"
6. *(Optional lab for those who want hands-on)*

---

## Pre-Workshop Setup

**Platform:** All hands-on work runs in Kaggle Notebooks — no local install required. Students must have a free Kaggle account.

**Instructor pre-work (do before the session):**
- Fork and run the three Kaggle notebooks listed below so they are pre-loaded with the datasets
- Download the Women's Clothing Reviews dataset (Segment 1 LLM demo) — 23K rows, ~2MB
- Pre-install `bertopic` and `sentence-transformers` in the Kaggle notebook environment (add to requirements cell at top of notebook)
- Prepare the 3-question Ignorance Quiz (slides or live polling tool — Mentimeter, Slido, or simple hand-raise)
- Print or display the "chimpanzee baseline" visual (see Opening section)

**Required Kaggle datasets (pre-download links):**
- Segment 1: [REES46 Multi-Category Store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store)
- Segment 1 LLM: [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews)
- Segment 2: [Multi-Touch Attribution Dataset](https://www.kaggle.com/datasets/vivekparasharr/multi-touch-attribution)
- Segment 3: [Telco Customer Churn IBM Extended](https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset)

**Python environment (Kaggle default + additions):**
```
pandas, numpy, matplotlib, seaborn, plotly  # Kaggle default
lifelines                                    # pip install lifelines
marketing-attribution-models                 # pip install marketing-attribution-models
bertopic                                     # pip install bertopic
sentence-transformers                        # pip install sentence-transformers
```

**Visual artifacts needed (instructor to prepare separately):**
- Ignorance Quiz slides: 3 questions with multiple-choice options plus reveal slides showing correct answers and "chimpanzee baseline"
- One slide per concept showing the core definition (4 slides total)
- Funnel diagram for Segment 1 (view → cart → checkout → purchase)
- Attribution model comparison table for Segment 2 (last-click / first-click / linear / Markov)
- Survival curve diagram for Segment 3
- "Week in the life" sketch for Closing
- Case study summary slides: JCPenney, New Coke, eBay NBER, P&G, Groove, Booking.com

---

## Segment Details

### Opening (25 min) — "The Briefing Room"

**Objective:** Prove to students — with data, in 5 minutes — that their intuition about marketing is systematically wrong. Not slightly off. Worse than random. Then frame the entire day as the fix.

**Why this works:** Hans Rosling demonstrated in *Factfulness* that audiences of experts systematically underperform random chance on factual questions about the world. The effect is not ignorance — it is *systematic bias*. The same dynamic applies to marketing data: practitioners have strong intuitions that are reliably wrong in specific, predictable ways. Starting with this proof does three things: (1) it creates intellectual humility, (2) it makes students genuinely curious about the correct answers, and (3) it establishes the instructor's authority through surprise rather than credentials.

#### The Ignorance Quiz (10 min)

**Setup:** Three multiple-choice questions displayed one at a time. Students answer by hand-raise, live poll (Mentimeter/Slido), or written on paper. Record the room's distribution visibly.

**Question 1: "What percentage of online shopping carts are abandoned before purchase?"**
- A) 20–30%
- B) 40–50%
- C) 60–75%
- D) 80–90%

*What most people guess:* B (40–50%). The intuition is that most people who put something in a cart are somewhat serious about buying it.

*Reality:*C — approximately 70%, consistently across industries and years. The [Baymard Institute meta-analysis](http s://baymard.com/lists/cart-abandonment-rate) of 49 studies finds an average of 70.19%. Students are shocked because they project their own shopping behavior (relatively deliberate) onto the general population.

*Instructor note:* After revealing the answer, pause. Ask: "How many of you got this right?" Count hands. Usually fewer than 33% of the room.

**Question 2: "If an e-commerce site's conversion rate drops 20% month-over-month, which part of the funnel is most likely responsible?"**
- A) Traffic/awareness (fewer people arriving)
- B) Product page engagement (people leave without adding to cart)
- C) Checkout process (cart abandonment spikes)
- D) It's equally likely to be any stage

*What most people guess:* A (traffic) or B (product pages). The intuition is "fewer people coming in" or "people aren't interested in the products."

*Reality:* C — checkout process problems are the most common culprit for sudden conversion drops, because checkout is where the most friction points accumulate (payment processing, shipping costs revealed, account creation required, mobile UX issues). Traffic and product engagement tend to change gradually; checkout breaks suddenly. This is exactly what Segment 1 will demonstrate.

*Instructor note:* The "correct" answer here is deliberately arguable — the point is not that C is always right, but that most people never even consider it. They jump to the top of the funnel because it feels most controllable.

**Question 3: "A company is already the #1 search result for its own brand name. Does buying paid search ads on that brand name increase total sales?"**
- A) Yes — it captures clicks that might go to competitors
- B) No — people who search for you will find you anyway
- C) It depends on the industry

*What most people guess:* A or C. The intuition is that ads must do *something* — you see the ad, you click, you buy.

*Reality:* B — at least for large brands. The landmark [eBay/NBER study (2014)](https://faculty.haas.berkeley.edu/stadelis/tadelis.pdf) found that when eBay stopped buying branded search ads, the vast majority of those clicks simply moved to the organic listing directly below. The incremental revenue from branded paid search was near zero. The ads were paying for traffic that was already coming for free.

**Source:** Blake, T., Nosko, C., & Tadelis, S. (2015). "Consumer Heterogeneity and Paid Search Effectiveness: A Large-Scale Field Experiment." *Econometrica*, 83(1), 155–174. [NBER Working Paper](https://faculty.haas.berkeley.edu/stadelis/tadelis.pdf)

#### The Chimpanzee Baseline (3 min)

After all three questions, show the results:

*"If a chimpanzee answered these three multiple-choice questions by throwing darts at the board, it would get 33% right on average. Let's see how this room did."*

Display the room's accuracy rate. In Rosling's experience — and in marketing workshops — experts typically score at or below the chimpanzee baseline. This is not because they are stupid. It is because their intuitions are *systematically biased* in specific directions: they overestimate top-of-funnel effects, underestimate friction, and believe ads work when they do not.

*"You are not randomly wrong. You are predictably wrong. That's actually good news — it means there are specific analytical tools that correct these specific biases. That's what today is about."*

#### The Detective Briefing (7 min)

Transition into the narrative frame:

*"You've just been hired as the analytics team at a mid-size e-commerce company. Three crises have landed on your desk this week. The CEO wants answers by Friday. Here's what you're walking into."*

Present the three scenarios on one slide each — just the business situation, no analysis yet:

1. **Monday's crisis:** "Conversion dropped 20% last month. The head of product says it's a traffic problem. The head of marketing says the campaigns are fine. Everyone has a theory. Nobody has looked at the data." → *This becomes Segment 1.*

2. **Wednesday's crisis:** "The CFO just got the quarterly attribution report. Paid ads are taking credit for 60% of conversions. She wants to cut organic content and double the paid budget. The content team says this will destroy the pipeline. Both sides have data. Both sides are confident. Both sides cannot be right." → *This becomes Segment 2.*

3. **Friday's crisis:** "Monthly churn just hit 4.2% — double the target. The product team says it's because engagement is dropping. They want to build a push notification system to re-engage inactive users. The data science team ran a correlation: daily logins predict retention with r=0.7. Seems open and shut." → *This becomes Segment 3.*

*"Each of these is a trap. The obvious answer is wrong in each case. Your job this week — today — is to figure out why."*

#### Framing the Day (5 min)

*"To solve these three cases, you need four tools. Not Python libraries — ways of thinking."*

Show the four concepts briefly (one slide, four bullets). Do not explain them yet. Just name them:
- Problem Decomposition
- Comparison Thinking
- Attribution
- Correlation vs. Causation

*"By the end of today, you'll have used all four. And we'll come back to this quiz to see if your intuitions have changed."*

**Key message:** Tools and LLMs are one instrument. The thinking is the skill.

---

### Segment 1 (65 min) — Chapter 1: "The Crime Scene" — Problem Decomposition × E-commerce Conversion Drop

#### The Hook: Real Company Disasters (8 min)

Before touching any data, open with two real stories that make students feel what happens when companies act on intuition instead of analysis:

**Story 1: JCPenney's $985 million mistake**

In 2011, JCPenney hired Ron Johnson (fresh from building Apple's retail stores) as CEO. Johnson conducted extensive consumer surveys. Customers said they hated coupons and fake "sales" — they wanted simple, honest, everyday low prices. Johnson believed them. He eliminated all coupons, sales events, and markdowns in favor of "Fair and Square" pricing.

Revenue dropped 25% in the first year. $985 million in lost sales. Stock fell 55%. Johnson was fired after 17 months.

What went wrong? Johnson trusted *stated preferences* (what people say they want) over *revealed preferences* (what they actually do). The coupon behavior was deeply embedded — customers said they hated coupons, but their purchasing behavior showed they needed the psychological trigger of a "deal." No amount of asking customers what they want will substitute for observing what they actually do.

**Source:** [Business Insider — The Rise and Fall of Ron Johnson at JCPenney](https://www.businessinsider.com/jcpenney-ron-johnson-disaster-2013-4), [Forbes — JCPenney's Failed Strategy](https://www.forbes.com/sites/panosmourdoukoutas/2013/09/27/a-strategic-mistake-that-haunts-j-c-penney/)

**Story 2: New Coke — 200,000 taste tests, still wrong**

In 1985, Coca-Cola conducted the largest taste test in history. 200,000 blind taste tests confirmed that consumers preferred the new, sweeter formula. The data was overwhelming. They launched New Coke.

The backlash was immediate and volcanic. Coca-Cola received 40,000 complaint calls and letters. They reversed course within 79 days, bringing back "Coca-Cola Classic."

What went wrong? The taste tests measured sip preference, not drinking preference (people prefer sweeter in a sip test but not over a full can). More fundamentally, the test measured taste in isolation from brand meaning, nostalgia, and identity. The analytical framework was wrong — they decomposed the problem as "taste preference" when the real variable was "brand relationship."

**Source:** [Coca-Cola Company — The Real Story of New Coke](https://www.coca-colacompany.com/about-us/history/the-real-story-of-new-coke)

**The bridge to Segment 1:**

*"Both of these companies had data. A lot of data. They still got it catastrophically wrong. The problem was not insufficient data — it was asking the wrong question and decomposing the problem along the wrong dimensions. That's what Problem Decomposition prevents. Let's see how it works."*

#### The Prediction Challenge (5 min)

Present the scenario:

*"Your e-commerce site's conversion rate dropped 20% from October to November. You have the data: 4.6 million user events across two months. Before we touch the data — where do you think the drop happened?"*

**Physical hand-raise poll:**
- "Raise your hand if you think the drop is in **traffic** — fewer people arriving at the site."
- "Raise your hand if you think it's in **product page engagement** — people browse but don't add to cart."
- "Raise your hand if you think it's in **checkout** — people add to cart but don't complete the purchase."
- "Raise your hand if you think it's **spread across all stages equally**."

Instructor counts and writes the distribution on the whiteboard/slide. This stays visible for the rest of the segment.

*Expected pattern:* Most students pick traffic or product engagement. Very few pick checkout. Almost nobody says "I don't know — I need to see the funnel breakdown first."

*"Notice that you all just made a diagnosis without looking at the patient. That instinct — to jump to a hypothesis before decomposing the problem — is exactly the trap. Let's open up the data."*

**Business question:** *"Conversion dropped 20% last month. Why?"*

**The intuition trap:** Students run random queries, try to correlate everything, check the most obvious channels. This is vibe-coded analysis — it finds noise, not signal.

#### Concept 1: Problem Decomposition (35 min)

**The framework (10 min):**
- Break vague problem into funnel stages: Acquisition → Product Page → Cart → Checkout → Purchase
- Each stage has a conversion rate — isolate *where* the drop occurs before asking *why*
- Then segment by device, channel, cohort, geography
- Structure: Funnel → Cohort → Segment → Channel
- Key principle: *Find where before asking why.* This single discipline separates structured analysis from vibe-coded guessing.

**Live demonstration with REES46 data (15 min):**
- Show October funnel: view → cart → purchase conversion rates per stage
- Show November funnel side-by-side
- The drop is concentrated in one stage — cart to purchase (checkout)
- Further decompose: by device type → the drop is almost entirely in mobile
- Further decompose: by time-of-day → the drop is consistent across times, ruling out a temporary server issue

**The reveal (5 min):** The drop was concentrated in mobile checkout — invisible without decomposition. A UI element looked tappable but wasn't. Oct vs. Nov comparison made the anomaly visible.

*"Look back at the whiteboard. How many of you guessed checkout? Almost none. And that's not because you're bad analysts — it's because the instinct to guess before decomposing is universal. The framework saves you."*

**Connection to real cases (5 min):**

Two additional real-world examples of counterintuitive findings from structured decomposition:

- **Booking.com's 25,000 A/B tests:** Booking.com runs more controlled experiments than almost any company on earth. One finding: showing that a property was *sold out* on certain dates actually *increased* bookings for available dates. The intuition says scarcity messaging should drive people away. The decomposed data showed it created urgency. This finding would never have emerged from top-line metrics — it required funnel decomposition by message type.

  **Source:** [Harvard Business Review — Building a Culture of Experimentation at Booking.com](https://hbr.org/2020/03/building-a-culture-of-experimentation)

- **Etsy's infinite scroll experiment:** Etsy tested infinite scroll on search results (removing pagination). The intuition was that reducing friction would increase engagement and purchases. Decomposed analysis showed: page views increased (people scrolled more), but add-to-cart and purchases *decreased*. Infinite scroll increased shallow browsing and reduced deliberate selection. Etsy reverted the change.

  **Source:** [Dan McKinley — Design for Continuous Experimentation (Etsy)](https://mcfunley.com/design-for-continuous-experimentation)

#### Concept 2: Comparison Thinking — Introduction (10 min)

- The REES46 dataset has October and November files — this is naturally a before/after comparison
- Show: Oct funnel vs. Nov funnel side by side
- Introduce the concept name: any finding needs a comparison class. "Conversion is 2%" means nothing without a baseline.
- *"When someone shows you a number, your first question should always be: compared to what?"*
- This will be deepened in Segment 2

#### LLM Entry Point (20 min)

Customer reviews from the same period → BERTopic clustering to surface qualitative signal confirming the mobile UX issue.

- Dataset: [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) — 23K reviews with free-text column. Not the same site as REES46 but representative of real e-commerce review text.
- Instructor framing: "Imagine these are reviews from the same store during the conversion drop. What would you look for in text?"
- BERTopic clusters reveal: one cluster is "mobile checkout difficulty" type language — corroborating the funnel finding
- LLM used as *one corroborating tool*, not the answer

```python
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic

model = SentenceTransformer("all-MiniLM-L6-v2")  # runs on CPU, fast
reviews = df["Review Text"].dropna().tolist()
embeddings = model.encode(reviews, show_progress_bar=True)

topic_model = BERTopic(language="english", nr_topics=10)
topics, probs = topic_model.fit_transform(reviews, embeddings)
topic_model.get_topic_info()
```

#### Segment 1 Reflection (2 min)

*"You came in thinking the conversion drop was a traffic problem. The data showed it was a mobile checkout problem. The method that found it was not sophisticated — it was structured. Funnel, then segment, then compare. That's Problem Decomposition. You'll use this every Monday and Tuesday of your career."*

**Dataset:** [REES46 Multi-Category Store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store)
- 4.6M real events: view / cart / purchase, two monthly files (Oct vs Nov 2019)

**Supporting notebook:** [E-Commerce Funnel Analysis (Kaggle)](https://www.kaggle.com/code/malyshevartem/e-commerce-funnel-analysis)

**Optional lab (10 min, for those who want hands-on):**
- *Task:* Given the REES46 October data, build a 3-stage funnel (view → cart → purchase). Find the stage with the biggest drop-off. Write one sentence hypothesis for why.
- *Starting point:* Segment 1 Kaggle notebook, pre-loaded, cell 4 already filters for event types
- *Expected output:* A funnel table with conversion rates per stage + one hypothesis sentence
- *Debrief:* Instructor shows the same analysis on November data — the drop-off stage changes. Ask: what does that tell you?

---

### Segment 2 (110 min) — Chapter 2: "The Suspects" — Attribution + Comparison Thinking × SaaS Channel ROI

#### The Hook: Real Company Disasters (10 min)

*"In Chapter 1, we found the crime scene — the conversion drop was in mobile checkout, not traffic. But now the investigation gets harder. The CFO's attribution report says paid ads are responsible for 60% of conversions. She wants to cut organic content and double paid. Before we accept that conclusion, let me tell you about two companies that believed their attribution reports."*

**Story 1: eBay discovers paid search ads are worthless**

In 2013, eBay partnered with economists at the National Bureau of Economic Research to run one of the largest controlled experiments in digital advertising history. They systematically turned off paid search ads in randomly selected geographic markets and measured the effect on sales.

The result was devastating: for branded searches ("eBay shoes"), turning off ads had *virtually zero effect on sales*. People who searched for eBay were going to click on eBay whether they saw an ad or not. The organic listing captured the traffic. eBay had been paying Google for clicks it was getting for free.

For non-branded searches, the results were marginally positive but overwhelmingly concentrated among users who had never purchased before. For existing customers — eBay's core revenue base — paid search ads produced no incremental revenue whatsoever.

The attribution system told eBay that paid search was one of their most valuable channels. The controlled experiment told them it was close to worthless for their existing customer base.

**Source:** Blake, T., Nosko, C., & Tadelis, S. (2015). "Consumer Heterogeneity and Paid Search Effectiveness: A Large-Scale Field Experiment." *Econometrica*, 83(1), 155–174. [NBER Working Paper](https://faculty.haas.berkeley.edu/stadelis/tadelis.pdf)

**Story 2: P&G cuts $200 million in digital ads — nothing happens**

In 2017, Procter & Gamble — the world's largest advertiser — cut $200 million from its digital advertising budget. The stated reason was concern about ad fraud, brand safety, and viewability. But the unstated question was: were these ads doing anything?

The answer, per P&G's own CFO Jon Moeller: "We didn't see a reduction in growth rate." Sales were unaffected. $200 million in annual spending had produced no measurable incremental revenue.

P&G's Chief Brand Officer Marc Pritchard described the digital advertising supply chain as "murky at best, fraudulent at worst." The attribution data had said the ads were working. The business results said otherwise.

**Source:** [Wall Street Journal — P&G Cuts More Than $100 Million in Digital Ad Spending](https://www.wsj.com/articles/p-g-cuts-more-than-100-million-in-largely-ineffective-digital-ads-1501191104), [Marketing Week — P&G's $200M Digital Ad Cut](https://www.marketingweek.com/pg-cuts-200m-digital-ad-spend/)

**The bridge to Segment 2:**

*"eBay and P&G are not outliers. They are the norm. Every company with a last-click attribution system is making the same mistake — giving credit to the last thing a customer touched before buying, regardless of whether that thing actually influenced the decision. Today you'll see exactly how this works, and why the model you choose changes the business recommendation."*

#### The Prediction Challenge: Write Your Budget Recommendation (7 min)

This is the centerpiece prediction moment of the workshop. It must be done on paper or in a shared doc so the predictions remain visible.

**Setup:** Show students a simplified last-click attribution table from the Multi-Touch Attribution dataset:

| Channel | Last-Click Conversions | % of Total |
|---|---|---|
| Paid Search | 312 | 38% |
| Display Ads | 198 | 24% |
| Organic Search | 143 | 17% |
| Email | 112 | 14% |
| Social Media | 57 | 7% |

*"You're the marketing analyst. The CMO has asked you to recommend next quarter's budget allocation based on this data. You have a total budget of $500K. Write down how you'd allocate it across these five channels. Write it on paper. Don't discuss with neighbors. You have 3 minutes."*

**Wait the full 3 minutes.** Students must commit in writing.

*"Keep your allocation visible. We're going to come back to this."*

*Expected pattern:* Most students allocate 35-50% to Paid Search, 5-15% to Social Media, roughly mirroring the last-click percentages. This is the intuitive and wrong answer.

**Business question:** *"Should we double down on paid ads or organic content?"*

**The intuition trap:** Last-click attribution says paid ads win — they get credit for the most conversions. Budget gets reallocated to paid. Organic gets cut.

#### Concept 1: Comparison Thinking — Deep Dive (30 min)

- Recap from Segment 1: comparison needs a valid comparison class
- What makes a comparison valid? Introduce treatment vs. control, confounders, randomization
- A/B testing: the gold standard — and why you usually can't run it in marketing
- When you can't A/B test: before/after with controls, matched markets, holdout regions

**Real-world example — Bing's $100 million lesson:**

Microsoft's Bing ran a controlled experiment testing a change to their ad headline display. The experiment was not expected to have a significant effect — it was a minor UI change. But the results showed a 12% increase in revenue per search. At Bing's scale, that translated to over $100 million in annual revenue.

The point: this finding came from a controlled A/B test. Without the test, the change might never have been made — or might have been made without anyone knowing its true impact. Bing now runs thousands of controlled experiments per year, and most of them produce null or negative results. The few that work more than pay for the testing infrastructure.

*"The $100 million finding was one test out of thousands. Most tests fail. That's not a bug — that's comparison thinking working correctly. Most ideas don't work. The test tells you which ones do."*

**Source:** Kohavi, R. & Thomke, S. (2017). "The Surprising Power of Online Experiments." *Harvard Business Review*. [HBR Article](https://hbr.org/2017/09/the-surprising-power-of-online-experiments)

- Show: "paid ads outperform organic" measured in two different comparison frameworks — different conclusions

#### Concept 2: Attribution (50 min)

**The framework (15 min):**
- Attribution is Comparison Thinking applied to multi-step journeys
- A customer doesn't just click one ad and buy. They see a social post, read a blog, click a paid ad, then convert. Who gets credit?
- Walk through 5 models on the *same dataset*, show how the budget recommendation changes:
  - Last-click: paid wins
  - First-click: organic wins
  - Linear: split evenly
  - Time-decay: recency-weighted
  - Markov chain: removal effect — what happens if we remove organic from the funnel entirely?

**Live demonstration with MTA data (25 min):**

Run the five attribution models on the Multi-Touch Attribution dataset and display the results side by side:

| Channel | Last-Click | First-Click | Linear | Time-Decay | Markov |
|---|---|---|---|---|---|
| Paid Search | 38% | 15% | 22% | 30% | 21% |
| Display Ads | 24% | 28% | 21% | 19% | 18% |
| Organic Search | 17% | 32% | 23% | 18% | 29% |
| Email | 14% | 12% | 18% | 20% | 19% |
| Social Media | 7% | 13% | 16% | 13% | 13% |

*(Note: Exact numbers will depend on the dataset; this illustrates the pattern. Instructor should run in advance and use real numbers.)*

**The Markov reveal (10 min):**

The Markov chain model asks: "What happens to total conversions if we remove each channel entirely from the customer journey?"

- Removing Paid Search: conversions drop moderately — some of these conversions still happen through other paths
- Removing Organic Search: conversions collapse — organic created the intent that fed every other channel

*"Now look back at your budget allocation from 15 minutes ago. You gave Paid Search 38% or more, and Organic Search 17% or less. The Markov model says Organic is the most important channel in the funnel. If you had followed your intuition, you would have cut the channel that makes all the other channels work."*

Pause. Let students look at their written allocations.

*"This is not a data problem. This is a framework problem. You had all the data. The data didn't save you — the wrong model gave you the wrong answer with perfect confidence."*

- Shapley values briefly: "fairest" split by game theory contribution — each channel gets credit proportional to its marginal contribution across all possible orderings of channels

**The reveal:** Paid ads "worked" because organic content created intent 2–3 weeks earlier. Last-click attribution made paid look like the full story. Cutting organic would have destroyed the pipeline that feeds paid.

#### Segment 2 Reflection (3 min)

*"This is why eBay found their paid search was worthless. This is why P&G cut $200 million and nothing happened. The ads were taking credit for conversions that would have happened anyway. The attribution model told them the ads were working. A better attribution model — or better yet, a controlled experiment — told them the truth."*

*"You now have two tools: Problem Decomposition (find where) and Attribution (find who deserves credit). But there's one more trap waiting — the most dangerous one."*

**Dataset:** [Multi-Touch Attribution Dataset (Kaggle)](https://www.kaggle.com/datasets/vivekparasharr/multi-touch-attribution)
- 586K rows: customer journey paths + conversion flag
- Columns: Cookie, Time, Interaction (channel), Conversion

**Libraries:**
- `pip install marketing-attribution-models` — [DP6 library](https://github.com/DP6/Marketing-Attribution-Models): all major attribution models in one class
- Optional deeper dive: [PyMC-Marketing](https://www.pymc-marketing.io/) for Bayesian MMM

**Supporting notebooks:**
- [Multitouch Attribution Modelling (Kaggle)](https://www.kaggle.com/code/hughhuyton/multitouch-attribution-modelling) — implements all 5 models
- [Bayesian SaaS Attribution (GitHub)](https://github.com/olivierzach/bayesian-marketing-attribution) — real SaaS 7-channel data

**Optional lab (20 min, for those who want hands-on):**
- *Task:* Run last-click and Markov chain attribution on the Kaggle MTA dataset. Build a table showing revenue attributed to each channel under each model. Which channel's share changes the most? What would you recommend to the marketing team?
- *Starting point:* Segment 2 Kaggle notebook, `AttributionModel` class already imported, sample journey data loaded
- *Expected output:* Two-column table (last-click vs. Markov share per channel) + one-sentence budget recommendation
- *Debrief:* Instructor shows the "removal effect" table — the channel most undervalued by last-click is organic search

**Real case:** [Marketer's Guide to Markov and Shapley Attribution](https://ankitbagga.medium.com/marketers-guide-to-markov-and-shapley-multi-channel-attribution-models-e5dcbcccd4da) — documents a real e-commerce company that shifted from last-click to Markov and changed paid budget allocation by ~30%.

---

### Segment 3 (75 min) — Chapter 3: "The Motive" — Correlation vs. Causation × Subscription Churn

#### The Hook: The Red Herring (8 min)

*"We've found the crime scene. We've identified the suspects. Now we need to find the motive. But here's where investigations go wrong most often — everyone thinks they already know the motive. And they're about to build an entire intervention around a red herring."*

**Story: Groove discovers churn isn't about engagement — it's broken onboarding**

Groove, a customer support SaaS company, was losing customers fast. Their initial analysis showed exactly what you'd expect: customers who logged in frequently and used multiple features had high retention. Customers who didn't engage churned.

The obvious conclusion: build re-engagement campaigns. Send push notifications. Email inactive users. Gamify daily usage.

Instead, Groove's team dug deeper. They tracked user behavior session by session, from the moment of signup. What they found reframed the entire problem: users who churned had *never completed onboarding*. They weren't "disengaged" — they had never been engaged in the first place. The low-engagement pattern was not a *cause* of churn — it was a *symptom* of a broken first-run experience.

Groove rebuilt their onboarding flow. The result: 30-day churn dropped by 40%. No push notifications. No re-engagement emails. No gamification. Just fixing the thing that was actually broken.

*"If Groove had followed the correlation — low engagement causes churn — they would have built a push notification system that annoyed already-frustrated users into unsubscribing faster. The correlation was real. The causal direction was backwards."*

**Source:** [Groove — How We Reduced Churn by 71%](https://www.groovehq.com/blog/reducing-churn), [CXL — 9 Real SaaS Churn Case Studies](https://cxl.com/blog/saas-churn/)

#### The Prediction Challenge (5 min)

*"It's Friday. Monthly churn is 4.2% — double target. The data science team shows you this correlation: daily active usage correlates with retention at r=0.7. Highly engaged users almost never churn. The product team proposes building a push notification system to boost daily active usage among at-risk users. If you were the product manager, what would you do?"*

**Hand-raise poll:**
- "Raise your hand if you'd **approve the push notification system** — the correlation is strong, it's worth trying."
- "Raise your hand if you'd **ask for more data** before deciding."
- "Raise your hand if you'd **reject it** — you suspect the correlation is misleading."

*Expected pattern:* Most students approve or ask for more data. Very few reject outright. Almost nobody articulates *why* the correlation might be misleading.

*"Most of you just greenlit an intervention based on a correlation. Let me show you why that's the most expensive mistake in this entire workshop."*

**Business question:** *"Who's about to churn and why?"*

**The intuition trap:** Users who log in daily never churn. Conclusion: send push notifications to increase logins. This is the classic correlation trap — engagement is a *symptom* of retention, not a *cause*.

#### Concept: Correlation vs. Causation (30 min)

**The framework (15 min):**
- Correlation: two things move together
- Causation: one thing changes *because of* the other
- Confounders: a third variable drives both (onboarding completion drives both logins AND retention)
- The test: intervening on the correlated variable produces no effect (or backfires)
- Marketing example graveyard: email open rate, session length, page views — all correlated, rarely causal

*"Here's the test: if daily logins cause retention, then forcing people to log in more should reduce churn. Does that sound right to you? Imagine getting a push notification every 4 hours from a SaaS tool you're already frustrated with. Would that make you stay? Or would that make you cancel faster?"*

*"That's the intuition check. But we don't have to rely on intuition — we have data."*

**The analytical framework (15 min):**
1. Build a survival curve — when do users actually churn? (Kaplan-Meier)
2. Segment at-risk cohorts — which groups churn faster?
3. Find a leading indicator that precedes churn, not just correlates with it
4. Propose a causal mechanism — is there a plausible story for *why* this drives churn?

**Live demonstration with Telco data:**

Build the Kaplan-Meier survival curves. Show:
- Overall survival curve: churn is heavily front-loaded (months 1–2)
- Segmented by contract type: month-to-month users churn at 3x the rate of annual contract users
- Segmented by engagement metrics (e.g., number of services): the effect is much smaller than the contract type effect

**The reveal:** Churn is concentrated in the first 60 days (the Telco data shows month-1 and month-2 as highest-churn periods). Users on month-to-month contracts churn at 3x the rate of annual contract users — the real signal is contractual commitment, not engagement behavior. The engagement pattern is a consequence of the contract type decision, not an independent lever.

*"The push notification system would have done nothing. The users who churn are not 'disengaged users who need a nudge.' They are month-to-month users who never committed to the product in the first place. The intervention is not re-engagement — it's onboarding and contract structure."*

*"This is exactly what Groove found. This is exactly what the Telco data shows. And this is the mistake that r=0.7 will lead you to make every single time if you don't ask: correlation or causation?"*

#### LLM Entry Point (20 min)

Cancellation reason free-text → BERTopic clustering → churn categories emerge.

- Dataset: `Churn Reason` column in the Telco IBM Extended dataset — actual text responses from churned customers
- Clusters reveal: price sensitivity, competitor offering, service issues, contract dissatisfaction
- Confirms the structural finding: contract type is the real variable, not usage

```python
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic

churned = df[df["Churn Label"] == "Yes"]["Churn Reason"].dropna().tolist()
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(churned, show_progress_bar=True)

topic_model = BERTopic(language="english", nr_topics=6)
topics, probs = topic_model.fit_transform(churned, embeddings)
topic_model.get_topic_info()
```

**The clusters tell the story:** Month-to-month churners cluster around "price" and "competitor offering." Annual contract churners who leave cluster around "service quality issues." Same churn metric, completely different causal stories. A single push notification campaign aimed at both groups would miss for both.

#### Segment 3 Reflection (2 min)

*"You started this segment ready to approve a push notification system. The correlation supported it. Your intuition supported it. And it would have been a complete waste of engineering time — or worse, it would have accelerated churn. The tool that saved you was asking one question: 'If I intervene on this variable, will it actually change the outcome?' If you can't answer yes with a causal mechanism, you don't have an intervention. You have a correlation."*

**Dataset:** [Telco Customer Churn IBM Extended (Kaggle)](https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset)
- 7K customers: demographics, contract type, tenure, services, monthly charges
- `Churn Reason` text column — direct input for BERTopic demo
- Kaplan-Meier on tenure shows month-1/2 concentration clearly in this dataset

**Libraries:**
- `pip install lifelines` — [lifelines](https://lifelines.readthedocs.io/) for Kaplan-Meier + Cox PH
- `pip install bertopic sentence-transformers` — text clustering
- Official SaaS notebook: [lifelines SaaS Churn](https://github.com/CamDavidsonPilon/lifelines/blob/master/examples/SaaS%20churn%20and%20piecewise%20regression%20models.ipynb)

**Optional lab (15 min, for those who want hands-on):**
- *Task:* Build a Kaplan-Meier survival curve for month-to-month vs. two-year contract customers. At which month does the biggest divergence appear? Write one sentence stating what you would tell the product team to investigate.
- *Starting point:* Segment 3 Kaggle notebook, `KaplanMeierFitter` already imported, tenure and contract type columns pre-cleaned
- *Expected output:* Two survival curves on the same plot + one-sentence recommendation
- *Debrief:* Instructor shows the churn reason text clusters — the BERTopic output for month-to-month churners skews heavily toward "price" and "competitor", while annual churners skew toward "service issues". Same retention problem, different causal story per segment.

**Real case:** [CXL — 9 Real SaaS Churn Case Studies](https://cxl.com/blog/saas-churn/)
- Groove reduced 30-day churn 40% by identifying that short-session users (< 2 min) never reached the activation feature — an onboarding fix, not a push notification campaign

---

### Closing (25 min) — "Case Closed"

**Objective:** Close the detective story. Return to the opening quiz. Make the skills feel real and employable. Show the path forward.

#### Return to the Ignorance Quiz (8 min)

*"At the beginning of today, I asked you three questions. Most of you were at or below the chimpanzee baseline. Let's revisit those questions — not to retest you, but to see how your thinking has changed."*

**Question 1 revisited: "What % of shopping carts are abandoned?"**

*"Now you know: the answer is ~70%. But more importantly, you now know that when someone tells you 'cart abandonment is high,' your first question is 'compared to what?' and your second question is 'at which stage of checkout?' That's Comparison Thinking and Problem Decomposition working together."*

**Question 2 revisited: "Which funnel stage is most likely responsible for a conversion drop?"**

*"Now you know: the answer is often checkout, not traffic. But more importantly, you know not to guess at all — you decompose the funnel first. You also know that a before/after comparison (October vs. November) makes the anomaly visible. You don't need a fancier model. You need a structured framework."*

**Question 3 revisited: "Do branded search ads increase sales?"**

*"Now you know: eBay proved they don't, at least for existing customers. But more importantly, you know why — the attribution model was giving paid search credit for conversions that organic search would have captured anyway. And you know how to check: a Markov removal effect, or better yet, a controlled experiment. The tool isn't the answer. The comparison framework is."*

*"At the start of today, you were worse than random on these questions. That's because your intuitions were systematically biased in specific ways. Now you have four tools to correct those biases:"*

1. **Problem Decomposition** — Find where before asking why
2. **Comparison Thinking** — Every claim needs a valid comparison class
3. **Attribution** — The model you choose changes the business decision
4. **Correlation vs. Causation** — If you can't articulate the causal mechanism, you don't have an intervention

*"These four tools won't make you right every time. But they will stop you from being confidently wrong."*

#### The "Week in the Life" Sketch (7 min)

A typical week for a marketing analyst at a mid-size SaaS company:

| Day | Activity | Concept in Action |
|---|---|---|
| Monday | Pull weekly funnel and attribution reports. Flag anomalies | Problem Decomposition |
| Tuesday | Investigate anomaly from Monday — decompose into funnel stages, device segments | Problem Decomposition |
| Wednesday | A/B test readout — did the homepage change improve conversion? Check comparison validity | Comparison Thinking |
| Thursday | Present channel attribution recommendation to growth team: where to shift budget? | Attribution |
| Friday | Review churn cohort for the week. Any early signals? Run survival curve update | Correlation vs. Causation |

*"Every single case we solved today maps to a day of the week in this job. These aren't academic exercises. This is Tuesday."*

#### LLMs in Context (5 min)

- LLMs are best for: unstructured text (reviews, support tickets, cancellation reasons, survey responses)
- LLMs do not help with: causal inference, valid comparisons, attribution model selection
- The mistake: using an LLM to tell you *why* something happened when you haven't done the structured analysis first

*"Today you saw BERTopic used twice — once to confirm a mobile checkout issue, once to confirm that churn causes differ by contract type. Both times, the LLM was a corroborating witness, not the detective. It confirmed what the structured analysis found. If you had started with the LLM, you would have gotten clusters of text without knowing which clusters matter or why."*

#### What to Learn Next (5 min)

The real frontier — measuring marketing causally when A/B testing is impossible:
- [Causal Inference for the Brave and True](https://matheusfacure.github.io/python-causality-handbook/) — free book, Python notebooks, written by a Netflix/Nubank data scientist
- [BBC Studios Geo Holdout Case Study](https://medium.com/bbc-studios-data-and-engineering/using-causal-inference-for-measuring-marketing-impact-how-bbc-studios-utilises-geo-holdouts-and-c9a8dac634c2) — a real company measuring OOH campaign impact using Bayesian synthetic control

*"The cases we solved today — JCPenney, eBay, P&G, Groove — all had one thing in common: the company eventually figured out the truth. But figuring it out cost them hundreds of millions of dollars and years of wasted effort. The analytical tools you learned today are how you figure it out before the money is spent."*

---

## Data & Resources Summary

### Datasets

| Dataset | Scenario | URL |
|---|---|---|
| REES46 Multi-Category Store | Segment 1 | https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store |
| Women's E-Commerce Clothing Reviews | Segment 1 LLM | https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews |
| Kaggle MTA Dataset | Segment 2 | https://www.kaggle.com/datasets/vivekparasharr/multi-touch-attribution |
| Bayesian SaaS Attribution (GitHub) | Segment 2 | https://github.com/olivierzach/bayesian-marketing-attribution |
| Telco IBM Extended Churn | Segment 3 | https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset |

### Python Libraries

| Library | Install | Use |
|---|---|---|
| `pandas`, `plotly` | built-in / `pip install plotly` | Funnel analysis, visualization |
| `lifelines` | `pip install lifelines` | Survival / churn analysis |
| `marketing-attribution-models` | `pip install marketing-attribution-models` | All attribution models |
| `bertopic` | `pip install bertopic` | Text topic clustering |
| `sentence-transformers` | `pip install sentence-transformers` | Text embeddings |
| `statsmodels` | `pip install statsmodels` | A/B testing |

### Key Notebooks

| Notebook | Scenario | URL |
|---|---|---|
| E-Commerce Funnel Analysis | Segment 1 | https://www.kaggle.com/code/malyshevartem/e-commerce-funnel-analysis |
| Cohort Analysis in Python | Segment 1 | https://www.kaggle.com/code/ahmetokanyilmaz/cohort-analysis-with-python |
| Multitouch Attribution Modelling | Segment 2 | https://www.kaggle.com/code/hughhuyton/multitouch-attribution-modelling |
| lifelines SaaS Churn Notebook | Segment 3 | https://github.com/CamDavidsonPilon/lifelines/blob/master/examples/SaaS%20churn%20and%20piecewise%20regression%20models.ipynb |
| Churn Survival Analysis | Segment 3 | https://www.kaggle.com/code/alessandromarceddu/churn-survival-analysis |

### Real Company Case Studies & Sources

| Case Study | Segment | Key Finding | Source |
|---|---|---|---|
| JCPenney "Fair and Square" pricing failure | Opening | Stated vs. revealed preferences — $985M loss trusting what customers said over what they did | [Business Insider](https://www.businessinsider.com/jcpenney-ron-johnson-disaster-2013-4), [Forbes](https://www.forbes.com/sites/panosmourdoukoutas/2013/09/27/a-strategic-mistake-that-haunts-j-c-penney/) |
| New Coke — 200K taste tests | Opening | Wrong decomposition — tested taste in isolation from brand meaning | [Coca-Cola Company](https://www.coca-colacompany.com/about-us/history/the-real-story-of-new-coke) |
| Booking.com 25K A/B tests | Segment 1 | Sold-out properties increased bookings — counterintuitive finding from decomposition | [HBR — Building a Culture of Experimentation](https://hbr.org/2020/03/building-a-culture-of-experimentation) |
| Etsy infinite scroll experiment | Segment 1 | More page views but fewer purchases — decomposition revealed shallow vs. deliberate browsing | [Dan McKinley — Design for Continuous Experimentation](https://mcfunley.com/design-for-continuous-experimentation) |
| eBay branded search ads (NBER) | Segment 2 | Paid search ads produced near-zero incremental revenue for existing customers | [NBER Working Paper — Tadelis et al.](https://faculty.haas.berkeley.edu/stadelis/tadelis.pdf) |
| P&G $200M digital ad cut | Segment 2 | Cut $200M in digital ads with no reduction in growth rate | [WSJ](https://www.wsj.com/articles/p-g-cuts-more-than-100-million-in-largely-ineffective-digital-ads-1501191104), [Marketing Week](https://www.marketingweek.com/pg-cuts-200m-digital-ad-spend/) |
| Bing $100M A/B test discovery | Segment 2 | Minor headline change produced $100M+ in annual revenue — found only through controlled experiment | [HBR — Surprising Power of Online Experiments](https://hbr.org/2017/09/the-surprising-power-of-online-experiments) |
| Groove churn reduction | Segment 3 | Churn was broken onboarding, not low engagement — push notifications would have backfired | [Groove Blog](https://www.groovehq.com/blog/reducing-churn), [CXL](https://cxl.com/blog/saas-churn/) |
| Markov attribution real e-commerce case | Segment 2 | Shifted from last-click to Markov, changed paid budget allocation by ~30% | [Medium — Ankit Bagga](https://ankitbagga.medium.com/marketers-guide-to-markov-and-shapley-multi-channel-attribution-models-e5dcbcccd4da) |

---

## Design Decisions

**Why a detective story narrative instead of separate modules?**
Students who vibe-code think in tools and solutions. Three separate modules would reinforce that pattern — "this is the churn tool, this is the attribution tool." A single detective story forces them to see the analytical thinking as transferable: the same investigative discipline (decompose, compare, attribute, test causality) applies to every case. The narrative frame also creates forward momentum — students want to solve the case, not just complete the module.

**Why start with an Ignorance Quiz instead of a dashboard?**
The original design used a live Looker Studio dashboard. The quiz is superior for three reasons: (1) it creates immediate personal engagement — students discover their own systematic biases, not a stranger's data; (2) it establishes the emotional arc of the day — "you are confidently wrong, and here's how to fix it"; (3) it gives the closing a natural callback — returning to the quiz questions with new analytical tools. This is the Hans Rosling technique: proving expert ignorance is more motivating than presenting expert knowledge.

**Why real company disasters instead of hypothetical scenarios?**
JCPenney lost $985M. P&G wasted $200M. eBay paid for free traffic. These are not pedagogical inventions — they are the actual consequences of the analytical failures this workshop teaches students to avoid. Real stakes create real attention. The disasters also serve as memorable anchors: months later, students remember "the JCPenney story" better than "the stated vs. revealed preferences concept."

**Why "prediction first" before every reveal?**
Prediction commits students emotionally. Writing down a budget allocation before seeing Markov results creates cognitive dissonance when their allocation turns out to be wrong. This dissonance is the learning mechanism — it makes the framework feel necessary rather than academic. The technique comes from research on "productive failure" (Kapur, 2008) and is the same method used by the best physics teachers (predict the outcome before running the experiment).

**Why scenarios before concepts?**
Vibe-coders are goal-driven. Start with the business problem (familiar territory), then show where their instinct fails, then introduce the concept as the solution. Concept-first would lose them in abstraction before they feel the need for it.

**Why is Comparison Thinking split across Segments 1 and 2?**
Comparison Thinking introduced superficially as a standalone concept teaches nothing. In Segment 1 it emerges naturally from the Oct vs. Nov dataset — "you need a baseline." In Segment 2 it is deepened through attribution model comparison, where the choice of comparison framework *is* the analytical decision. Students see the concept twice, at increasing depth, through concrete examples. This is more pedagogically sound than a single 40-minute block.

**Where do LLMs fit?**
LLMs appear in Segments 1 and 3 as *corroborating tools* for unstructured text — not as the analytical centerpiece. This satisfies the professor's 2–3 demo requirement while demonstrating the correct mental model: LLMs are one instrument in a broader analytical stack, best suited for extracting signal from free-form text *after* structured analysis has identified where to look.

**Why not include causal inference as a core module?**
Causal inference (DiD, synthetic control, geo lift) is the real frontier but requires a foundation the students don't yet have. It is introduced in the closing as "what's next" so students leave with a clear learning path rather than overwhelmed.

**Why Kaggle Notebooks as the platform?**
All datasets are natively available. No local install required. The environment is consistent across students. The instructor can share a forked notebook with pre-loaded data. For a 5-hour session with vibe-coders who may not have a configured local environment, this eliminates setup time entirely.
