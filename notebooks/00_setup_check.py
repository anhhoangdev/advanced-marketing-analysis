# notebooks/00_setup_check.py
# %% [markdown]
# # The Case of the Vanishing Conversions — Setup Check
#
# **Run this notebook BEFORE the workshop begins.**
#
# This verifies that all evidence files (datasets), forensic tools (libraries),
# and lab equipment are ready for the investigation.
#
# All cells should run without errors. If any fail, fix before the session starts.

# %% Install forensic tools
# Run once — takes ~3 minutes on Kaggle
import subprocess
packages = [
    "lifelines",
    "marketing-attribution-models",
    "bertopic",
    "sentence-transformers",
]
for pkg in packages:
    subprocess.run(["pip", "install", pkg, "--quiet"], check=True)
print("All forensic tools installed.")

# %% Verify tool access
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from lifelines import KaplanMeierFitter
from marketing_attribution_models import MAM
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
print("All imports successful. Tools are ready.")

# %% Verify evidence files (datasets)
# Chapter 1: The Crime Scene — REES46 e-commerce event data
df_oct = pd.read_csv(
    "/kaggle/input/ecommerce-behavior-data-from-multi-category-store/2019-Oct.csv",
    nrows=10_000
)
assert "event_type" in df_oct.columns, "REES46 Oct: missing event_type column"
assert "user_session" in df_oct.columns, "REES46 Oct: missing user_session column"
print(f"Evidence File 1a (REES46 Oct): {len(df_oct)} rows — OK")

df_nov_check = pd.read_csv(
    "/kaggle/input/ecommerce-behavior-data-from-multi-category-store/2019-Nov.csv",
    nrows=1_000
)
assert "event_type" in df_nov_check.columns, "REES46 Nov: missing event_type column"
print(f"Evidence File 1b (REES46 Nov): {len(df_nov_check)} rows — OK")

# Chapter 1: Witness statements — customer reviews
df_reviews = pd.read_csv(
    "/kaggle/input/womens-ecommerce-clothing-reviews/Womens Clothing E-Commerce Reviews.csv",
    nrows=1_000
)
assert "Review Text" in df_reviews.columns, "Reviews: missing Review Text column"
print(f"Evidence File 1c (Reviews): {len(df_reviews)} rows — OK")

# Chapter 2: The Suspects — channel attribution journeys
df_mta = pd.read_csv(
    "/kaggle/input/multi-touch-attribution/data.csv",
    nrows=10_000
)
assert "Cookie" in df_mta.columns, "MTA: missing Cookie column"
assert "Interaction" in df_mta.columns, "MTA: missing Interaction column"
assert "Conversion" in df_mta.columns, "MTA: missing Conversion column"
print(f"Evidence File 2 (MTA): {len(df_mta)} rows — OK")

# Chapter 3: The Motive — subscription churn records
df_telco = pd.read_csv(
    "/kaggle/input/telco-customer-churn-ibm-dataset/Telco_customer_churn.csv",
    nrows=1_000
)
assert "Churn Reason" in df_telco.columns, "Telco: missing Churn Reason column"
assert "Tenure Months" in df_telco.columns, "Telco: missing Tenure Months column"
print(f"Evidence File 3 (Telco): {len(df_telco)} rows — OK")

# %% [markdown]
# ## All evidence files verified. All tools ready.
#
# The investigation can begin.
#
# > *"Three companies. Three crises. One detective.
# > The data is on your desk. The CEO wants answers by Friday."*
