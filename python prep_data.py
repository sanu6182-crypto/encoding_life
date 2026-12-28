import os
import pandas as pd
import numpy as np

if not os.path.exists("raw_youtube.csv"):
    raise FileNotFoundError(
        "Could not find 'raw_youtube.csv'. Make sure it is in the same folder as prep_data.py."
    )

# 1. Load & standardize column names
df = pd.read_csv("raw_youtube.csv")
df.columns = df.columns.str.lower().str.strip()

df = df.rename(columns={
    "channel_name": "channel",
    "published_date": "published_at",
    "like_count": "likes",
    "comment_count": "comments"
})

# Parse dates, drop 0-view/broken rows, and remove duplicates
df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
df = df.dropna(subset=["published_at", "channel", "views"])
df = df[df["views"] > 0].copy()
df["likes"] = df["likes"].fillna(0)
df["comments"] = df["comments"].fillna(0)
df = df.drop_duplicates(subset=["channel", "title", "published_at"])

# 2. Keep only creators with at least 10 posts
creator_counts = df["channel"].value_counts()
valid_creators = creator_counts[creator_counts >= 10].index
df = df[df["channel"].isin(valid_creators)].copy()

# 3. Anonymize creator names (Strict PS requirement)
unique_creators = sorted(df["channel"].unique())
creator_map = {name: f"Creator_{i+1:03d}" for i, name in enumerate(unique_creators)}
df["creator_id"] = df["channel"].map(creator_map)
df = df.drop(columns=["channel"])  # Drop real names immediately

# 4. Engineer STRICTLY pre-post features (.shift(1) ensures zero data leakage)
df = df.sort_values(["creator_id", "published_at"]).reset_index(drop=True)

df["prev_avg_views_5"] = df.groupby("creator_id")["views"].transform(
    lambda x: x.shift(1).rolling(5, min_periods=1).mean()
)
df["prev_median_views_5"] = df.groupby("creator_id")["views"].transform(
    lambda x: x.shift(1).rolling(5, min_periods=1).median()
)
df["prev_std_views_5"] = df.groupby("creator_id")["views"].transform(
    lambda x: x.shift(1).rolling(5, min_periods=1).std().fillna(0)
)
df["prev_avg_views_20"] = df.groupby("creator_id")["views"].transform(
    lambda x: x.shift(1).rolling(20, min_periods=1).mean()
)

# Engagement rate (for Campaign Auditor & Influencer Intel)
df["eng_rate"] = (df["likes"] + df["comments"]) / df["views"]
df["prev_avg_eng_rate_5"] = df.groupby("creator_id")["eng_rate"].transform(
    lambda x: x.shift(1).rolling(5, min_periods=1).mean()
)

# Cadence & title features known before publishing
df["days_since_last_post"] = (
    df.groupby("creator_id")["published_at"].diff().dt.total_seconds() / 86400
).fillna(7).clip(upper=365)
df["post_count_so_far"] = df.groupby("creator_id").cumcount()
df["title_len"] = df["title"].astype(str).str.len()
df["title_word_count"] = df["title"].astype(str).str.split().str.len()
df["has_question_or_exclam"] = df["title"].astype(str).str.contains(r"[?!]").astype(int)
df["publish_dayofweek"] = df["published_at"].dt.dayofweek
df["publish_month"] = df["published_at"].dt.month

# Drop each creator's very first post (no prior history)
df = df.dropna(subset=["prev_avg_views_5"]).copy()

# 5. Chronological 80/20 Train-Test Split (No random splitting!)
cutoff_date = df["published_at"].quantile(0.80)
train_df = df[df["published_at"] <= cutoff_date].copy()
test_df = df[df["published_at"] > cutoff_date].copy()

print(f"Cutoff 'Today' Date: {cutoff_date.date()}")
print(f"Train rows: {len(train_df)} | Test rows: {len(test_df)} | Creators: {df['creator_id'].nunique()}")

train_df.to_csv("train_posts.csv", index=False)
test_df.to_csv("test_posts.csv", index=False)

# 6. Generate Simulated Pricing Table (INR) using ONLY training data
pricing = train_df.groupby("creator_id").agg(
    hist_avg_views=("views", "mean"),
    hist_median_views=("views", "median"),
    hist_avg_eng_rate=("eng_rate", "mean"),
    train_post_count=("views", "count")
).reset_index()

# Transparent simulated formula: Rs. 15,000 base + Rs. 0.25 per historical median view
pricing["simulated_price_inr"] = (15000 + pricing["hist_median_views"] * 0.25).round(-2)
pricing["is_simulated_price"] = True
pricing.to_csv("creators_pricing.csv", index=False)

print("Success! Created: train_posts.csv, test_posts.csv, and creators_pricing.csv")