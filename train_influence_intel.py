import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

# 1. Load prepared chronological datasets
train_df = pd.read_csv("train_posts.csv")
test_df = pd.read_csv("test_posts.csv")
pricing = pd.read_csv("creators_pricing.csv")

features = [
    "prev_avg_views_5",
    "prev_median_views_5",
    "prev_std_views_5",
    "prev_avg_views_20",
    "prev_avg_eng_rate_5",
    "days_since_last_post",
    "post_count_so_far",
    "title_len",
    "title_word_count",
    "has_question_or_exclam",
    "publish_dayofweek",
    "publish_month",
]

X_train, y_train_log = train_df[features], np.log1p(train_df["views"])
X_test, y_test = test_df[features], test_df["views"].values

# 2. Train 3 Quantile Models (P10 = Low, P50 = Expected, P90 = High -> 80% Interval)
models = {}
for name, q in [("low", 0.10), ("mid", 0.50), ("high", 0.90)]:
    model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=q,
        max_iter=200,
        learning_rate=0.05,
        random_state=42,
    )
    model.fit(X_train, y_train_log)
    models[name] = model

# Save trained models & feature list for the AI Co-Pilot backend
joblib.dump({"models": models, "features": features}, "influencer_intel_models.joblib")

# 3. Predict on future (unseen) test posts
pred_low = np.expm1(models["low"].predict(X_test))
pred_mid = np.expm1(models["mid"].predict(X_test))
pred_high = np.expm1(models["high"].predict(X_test))

# --- MANDATORY CHECK 1 & 2: TEMPORAL SPLIT & BASELINE COMPARISON ---
baseline_pred = test_df["prev_avg_views_5"].values

model_mae = mean_absolute_error(y_test, pred_mid)
base_mae = mean_absolute_error(y_test, baseline_pred)
model_mdape = np.median(np.abs(y_test - pred_mid) / y_test) * 100
base_mdape = np.median(np.abs(y_test - baseline_pred) / y_test) * 100

print("=== CHECK 1 & 2: TEMPORAL SPLIT & BASELINE ===")
print(f"Model (P50) MAE:       {model_mae:,.0f} | Median % Error (MdAPE): {model_mdape:.1f}%")
print(f"Baseline (5-Avg) MAE:  {base_mae:,.0f} | Median % Error (MdAPE): {base_mdape:.1f}%")

# --- MANDATORY CHECK 3: 80% CONFIDENCE INTERVAL CALIBRATION ---
in_interval = (y_test >= pred_low) & (y_test <= pred_high)
coverage = in_interval.mean() * 100

print("\n=== CHECK 3: 80% CONFIDENCE CALIBRATION ===")
print(f"Actual future views inside [P10, P90]: {coverage:.1f}% (Target: ~80.0%)")

# --- MANDATORY CHECK 4: Rs. 10,00,000 PLAN BACKTEST ---
test_eval = test_df[["creator_id", "views"]].copy()
test_eval["pred_mid"] = pred_mid
creator_perf = (
    test_eval.groupby("creator_id")
    .agg(
        pred_views_per_post=("pred_mid", "mean"),
        actual_views_per_post=("views", "mean"),
        test_posts=("views", "count"),
    )
    .reset_index()
    .merge(pricing, on="creator_id")
)

BUDGET = 1_000_000

def run_plan(df_creators, sort_col, budget=BUDGET, max_posts=3):
    df_s = df_creators.sort_values(sort_col, ascending=False)
    spent, actual_views, picks = 0, 0, []
    for _, row in df_s.iterrows():
        price = row["simulated_price_inr"]
        n_posts = min(max_posts, int((budget - spent) // price))
        if n_posts > 0:
            spent += n_posts * price
            actual_views += n_posts * row["actual_views_per_post"]
            picks.append((row["creator_id"], n_posts, n_posts * price))
    return spent, actual_views, picks

# Strategy A: Our Model's Predicted ROI (predicted views per rupee)
creator_perf["pred_views_per_rupee"] = (
    creator_perf["pred_views_per_post"] / creator_perf["simulated_price_inr"]
)
spent_ai, views_ai, picks_ai = run_plan(creator_perf, "pred_views_per_rupee")

# Strategy B: Naive "Biggest Creators" Baseline (highest historical views)
spent_big, views_big, picks_big = run_plan(creator_perf, "hist_avg_views")

lift = ((views_ai - views_big) / views_big) * 100
print("\n=== CHECK 4: Rs. 10,00,000 PLAN BACKTEST ON FUTURE POSTS ===")
print(f"AI Model Plan:    Spent Rs. {spent_ai:,.0f} -> Actual Future Views: {views_ai:,.0f} ({len(picks_ai)} creators)")
print(f"Top-Creator Plan: Spent Rs. {spent_big:,.0f} -> Actual Future Views: {views_big:,.0f} ({len(picks_big)} creators)")
print(f"Lift over Top-Creator Baseline: {lift:+.1f}%")
print("\nSaved trained models to: influencer_intel_models.joblib")