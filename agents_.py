import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

TOPICS = {
    "AI & Generative AI": ["ai", "gpt", "llm", "chatgpt", "deep learning", "neural", "nlp", "machine learning", "ml"],
    "Python & Coding": ["python", "coding", "programming", "pandas", "numpy", "django", "flask", "fastapi"],
    "SQL & Databases": ["sql", "mysql", "postgres", "database", "mongodb", "nosql"],
    "Power BI & Excel": ["power bi", "powerbi", "excel", "tableau", "dashboard", "dax", "vlookup"],
    "Data Career & Interviews": ["career", "interview", "resume", "job", "salary", "roadmap", "portfolio", "freelance"],
    "Web & Cloud": ["html", "css", "javascript", "react", "aws", "azure", "cloud", "docker", "git"],
}


def assign_topic(title: str) -> str:
    t = str(title).lower()
    for topic, kws in TOPICS.items():
        if any(kw in t for kw in kws):
            return topic
    return "General Tech & Data"


def run_all_agents():
    train_df = pd.read_csv("train_posts.csv")
    pricing = pd.read_csv("creators_pricing.csv")
    bundle = joblib.load("influencer_intel_models.joblib")
    models, features = bundle["models"], bundle["features"]

    train_df["published_at"] = pd.to_datetime(train_df["published_at"])
    train_df["topic"] = train_df["title"].apply(assign_topic)

    # --- AGENT 2: TREND SCOUT ---
    max_date = train_df["published_at"].max()
    recent = train_df[train_df["published_at"] > (max_date - pd.Timedelta(days=180))]
    prev = train_df[
        (train_df["published_at"] > (max_date - pd.Timedelta(days=360)))
        & (train_df["published_at"] <= (max_date - pd.Timedelta(days=180)))
    ]

    r_stats = recent.groupby("topic").agg(recent_posts=("views", "count"), recent_eng=("eng_rate", "mean"))
    p_stats = prev.groupby("topic").agg(prev_posts=("views", "count"), prev_eng=("eng_rate", "mean"))
    trend_df = r_stats.join(p_stats, how="outer").fillna(0.01)

    trend_df["post_growth"] = (trend_df["recent_posts"] - trend_df["prev_posts"]) / trend_df["prev_posts"]
    trend_df["eng_growth"] = (trend_df["recent_eng"] - trend_df["prev_eng"]) / trend_df["prev_eng"]
    trend_df["trend_score"] = (0.7 * trend_df["post_growth"] + 0.3 * trend_df["eng_growth"]).round(3)
    trend_df["trend_status"] = np.where(
        trend_df["trend_score"] > 0.20, "Rising",
        np.where(trend_df["trend_score"] < -0.10, "Cooling", "Stable"),
    )

    # --- AGENT 1: INFLUENCER INTEL (Trained Quantile Models) ---
    latest = train_df.sort_values("published_at").groupby("creator_id").tail(1).copy()
    X_latest = latest[features]
    latest["pred_low"] = np.expm1(models["low"].predict(X_latest)).round(0)
    latest["pred_mid"] = np.expm1(models["mid"].predict(X_latest)).round(0)
    latest["pred_high"] = np.expm1(models["high"].predict(X_latest)).round(0)

    # --- AGENT 3: CAMPAIGN AUDITOR (Anomaly Detection) ---
    audit = (
        train_df.groupby("creator_id")
        .agg(
            avg_eng_rate=("eng_rate", "mean"),
            std_eng_rate=("eng_rate", "std"),
            total_comments=("comments", "sum"),
            total_likes=("likes", "sum"),
            view_cv=("views", lambda s: s.std() / (s.mean() + 1e-6)),
            post_count=("views", "count"),
            top_topic=("topic", lambda s: s.value_counts().index[0]),
        )
        .reset_index()
    )
    audit["comment_like_ratio"] = audit["total_comments"] / (audit["total_likes"] + 1)
    audit["std_eng_rate"] = audit["std_eng_rate"].fillna(0)

    iso = IsolationForest(contamination=0.15, random_state=42)
    audit["anomaly_flag"] = iso.fit_predict(
        audit[["avg_eng_rate", "std_eng_rate", "comment_like_ratio", "view_cv"]]
    )

    def audit_reason(row):
        if row["anomaly_flag"] == 1:
            return "Trusted"
        reasons = []
        if row["view_cv"] > audit["view_cv"].quantile(0.85):
            reasons.append("highly volatile view spikes")
        if row["avg_eng_rate"] < audit["avg_eng_rate"].quantile(0.15):
            reasons.append("low engagement-to-view ratio")
        if row["comment_like_ratio"] < audit["comment_like_ratio"].quantile(0.15):
            reasons.append("few comments relative to likes")
        return "Needs Review: " + (", ".join(reasons) if reasons else "unusual engagement pattern")

    audit["audit_status"] = audit.apply(audit_reason, axis=1)

    # --- UNIFIED VIEW + CONFLICT RESOLUTION ---
    master = (
        latest[["creator_id", "pred_low", "pred_mid", "pred_high", "prev_avg_views_5"]]
        .merge(pricing[["creator_id", "simulated_price_inr", "hist_median_views", "train_post_count"]], on="creator_id")
        .merge(audit[["creator_id", "top_topic", "avg_eng_rate", "anomaly_flag", "audit_status"]], on="creator_id")
        .merge(trend_df[["trend_score", "trend_status"]], left_on="top_topic", right_index=True)
    )

    def resolve_conflict(row):
        trend_boost = 1.15 if row["trend_status"] == "Rising" else (0.85 if row["trend_status"] == "Cooling" else 1.0)
        if row["anomaly_flag"] == -1:
            if row["trend_status"] == "Rising":
                note = "CONFLICT RESOLVED: Rising topic, but Auditor flagged numbers -> capped at 1 trial post & 30% score penalty."
            else:
                note = "AUDIT PENALTY: Flagged for review -> capped at 1 trial post & 30% score penalty."
            return pd.Series([0.70 * trend_boost, 1, note])
        note = f"Aligned: Trusted metrics + {row['trend_status']} topic ({row['top_topic']})."
        return pd.Series([1.0 * trend_boost, 3, note])

    master[["agent_multiplier", "max_allowed_posts", "resolution_note"]] = master.apply(resolve_conflict, axis=1)
    master["roi_score"] = (master["pred_mid"] / master["simulated_price_inr"]) * master["agent_multiplier"]

    master.to_csv("master_creator_intel.csv", index=False)
    trend_df.reset_index().to_csv("trend_scout_summary.csv", index=False)
    return master, trend_df


def build_campaign_plan(master, budget=1_000_000, preferred_topics=None, exclude_creators=None, include_creators=None):
    df_c = master.copy()
    if exclude_creators:
        df_c = df_c[~df_c["creator_id"].isin(exclude_creators)]
    if preferred_topics:
        df_c["topic_bonus"] = df_c["top_topic"].isin(preferred_topics).astype(float) * 0.35 + 1.0
        df_c["final_score"] = df_c["roi_score"] * df_c["topic_bonus"]
    else:
        df_c["final_score"] = df_c["roi_score"]

    # Force-include any creator the manager explicitly asks to add
    if include_creators:
        df_c.loc[df_c["creator_id"].isin(include_creators), "final_score"] *= 10

    df_c = df_c.sort_values("final_score", ascending=False)
    spent, plan = 0, []
    for _, r in df_c.iterrows():
        price = r["simulated_price_inr"]
        n_posts = min(int(r["max_allowed_posts"]), int((budget - spent) // price))
        if n_posts > 0:
            spent += n_posts * price
            plan.append({
                "creator_id": r["creator_id"],
                "topic": r["top_topic"],
                "trend": r["trend_status"],
                "audit": r["audit_status"],
                "posts": n_posts,
                "spend_inr": int(n_posts * price),
                "exp_views_low": int(n_posts * r["pred_low"]),
                "exp_views_mid": int(n_posts * r["pred_mid"]),
                "exp_views_high": int(n_posts * r["pred_high"]),
                "resolution_note": r["resolution_note"],
            })
    return pd.DataFrame(plan), spent


if __name__ == "__main__":
    master, trends = run_all_agents()
    print("=== AGENT 2: TREND SCOUT ===")
    print(trends[["recent_posts", "prev_posts", "trend_score", "trend_status"]].sort_values("trend_score", ascending=False))

    print("\n=== AGENT 3: CAMPAIGN AUDITOR (Flagged for Review) ===")
    flagged = master[master["anomaly_flag"] == -1]
    print(flagged[["creator_id", "top_topic", "audit_status"]].to_string(index=False))

    plan_df, spent = build_campaign_plan(master, budget=1_000_000, preferred_topics=["AI & Generative AI", "Python & Coding"])
    print(f"\n=== SAMPLE Rs. 10,00,000 PLAN (Spent Rs. {spent:,.0f}) ===")
    print(plan_df[["creator_id", "topic", "trend", "posts", "spend_inr", "exp_views_low", "exp_views_mid", "exp_views_high"]].to_string(index=False))
    print("\nSaved: master_creator_intel.csv and trend_scout_summary.csv")