import json
import os
import re
import time
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from google import genai
from agents_ import TOPICS, build_campaign_plan, run_all_agents
def plot_confidence_chart(plan_df):
    df = plan_df.sort_values("exp_views_mid", ascending=True)
    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=df["creator_id"],
        x=df["exp_views_mid"],
        orientation="h",
        marker_color="#0F766E",
        error_x=dict(
            type="data",
            symmetric=False,
            array=df["exp_views_high"] - df["exp_views_mid"],
            arrayminus=df["exp_views_mid"] - df["exp_views_low"],
            color="#334155",
            thickness=2,
            width=6,
        ),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Expected (Mid): %{x:,.0f} views<br>"
            "80% Range: [%{customdata[0]:,.0f} – %{customdata[1]:,.0f}]<extra></extra>"
        ),
        customdata=df[["exp_views_low", "exp_views_high"]].values,
    ))

    fig.update_layout(
        title="Expected Views (80% Confidence Interval)",
        xaxis_title="Predicted Views (Low — Mid — High)",
        yaxis_title="",
        height=max(260, len(df) * 48),
        margin=dict(l=10, r=20, t=40, b=30),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig
def plot_budget_donut(plan_df):
    fig = go.Figure(data=[go.Pie(
        labels=plan_df["creator_id"],
        values=plan_df["spend_inr"],
        hole=0.52,
        textinfo="label+percent",
        hovertemplate="<b>%{label}</b><br>Budget: ₹%{value:,.0f} (%{percent})<extra></extra>",
        marker=dict(colors=["#0F766E", "#14B8A6", "#0284C7", "#6366F1", "#8B5CF6", "#F59E0B", "#EC4899"]),
    )])

    fig.update_layout(
        title="Budget Split by Creator",
        height=320,
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig

st.set_page_config(page_title="Spend It Right — AI Campaign Co-Pilot", layout="wide")
st.markdown("""
<style>
    /* Tighten top padding */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    /* Style KPI metric cards */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }
    /* Style starter buttons */
    [data-testid="stButton"] button {
        border-radius: 8px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# Load or run the 3 agents once and cache them
@st.cache_data
def load_agent_data():
    if os.path.exists("master_creator_intel.csv"):
        return pd.read_csv("master_creator_intel.csv")
    master, _ = run_all_agents()
    return master

master_df = load_agent_data()
VALID_TOPICS = list(TOPICS.keys()) + ["General Tech & Data"]

# --- SIDEBAR: API KEY & SESSION CONTROLS ---
with st.sidebar:
    st.title("Spend It Right")
    st.caption("AI-Native Creator Campaign Co-Pilot (Live2.ai × EnCode '27)")
    api_key = st.text_input(
        "Gemini API Key (Free from Google AI Studio)",
        value=os.environ.get("GEMINI_API_KEY", ""),
        type="password",
        help="Get a free key at https://aistudio.google.com/apikey",
    )
    st.divider()
    if st.button("Reset Campaign Session", use_container_width=True):
        st.session_state.clear()
        st.rerun()
    st.info(
        "**Data Transparency:** Predictions come from a trained Quantile Gradient Boosting model "
        "(80% confidence interval). Creator prices in ₹ are simulated."
    )

# Initialize session state
if "state" not in st.session_state:
    st.session_state.state = {
        "budget": 1_000_000,
        "preferred_topics": [],
        "exclude_creators": [],
        "include_creators": [],
        "goal_summary": "",
    }
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_plan" not in st.session_state:
    st.session_state.current_plan = None
    st.session_state.total_spent = 0


def parse_manager_intent(user_msg: str, current_state: dict, client) -> dict:
    """Use Gemini to update campaign constraints from plain English."""
    prompt = f"""
You are the intent parser for an AI creator-campaign planner.
Current campaign state: {json.dumps(current_state)}
Valid topics in our dataset: {json.dumps(VALID_TOPICS)}
All valid creator IDs look like Creator_001 to Creator_030.

Manager's new message: "{user_msg}"

Return ONLY a valid JSON object (no markdown fences) with these exact keys:
- "budget": integer in INR (convert '10 lakh' -> 1000000, '6 lakh' -> 600000; keep current if unchanged)
- "preferred_topics": list of matching strings ONLY from Valid topics above (keep current if unchanged)
- "exclude_creators": list of creator_ids to exclude (append to current if manager says drop/remove/exclude)
- "include_creators": list of creator_ids to force-include (append to current if manager says add/include)
- "asked_creator": string creator_id if manager asks "Why not Creator_XXX?" or asks about a specific creator, else null
- "goal_summary": short 1-sentence summary of the brand's goal
"""
    resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    raw = resp.text.strip()
    raw = re.sub(r"^```json\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
    return json.loads(raw)


def generate_grounded_explanation(user_msg: str, state: dict, plan_df: pd.DataFrame, spent: int, asked_creator: str, client) -> str:
    """Use Gemini to explain the plan using ONLY real model outputs (no invented numbers)."""
    plan_records = plan_df.to_dict(orient="records") if not plan_df.empty else []
    asked_info = None
    if asked_creator:
        match = master_df[master_df["creator_id"].str.lower() == asked_creator.lower()]
        if not match.empty:
            asked_info = match.iloc[0].to_dict()

    flagged_in_db = master_df[master_df["anomaly_flag"] == -1][["creator_id", "top_topic", "audit_status"]].to_dict(orient="records")

    prompt = f"""
You are a sharp, candid AI campaign planning colleague.
STRICT RULE: NEVER invent any numbers. Every rupee amount, view count, and status MUST come strictly from the JSON data below. Label prices as simulated.

Manager's message: "{user_msg}"
Campaign state: {json.dumps(state)}
Total Spent: Rs. {spent:,} out of Rs. {state['budget']:,}
Recommended Plan (from our trained Influencer Intel + Trend Scout + Campaign Auditor):
{json.dumps(plan_records, indent=2)}

Specific Creator Manager Asked About (if any):
{json.dumps(asked_info, indent=2) if asked_info else "None"}

Creators Flagged for Review by Campaign Auditor (for context on who was skipped/penalized):
{json.dumps(flagged_in_db, indent=2)}

Respond like a capable colleague in concise, clear prose + short bullets:
1. Directly address what the manager asked (if they asked "Why not Creator_XXX?", explain using that creator's exact predicted views, simulated price, trend status, and audit status).
2. Summarize the plan's expected reach (give the exact Low-to-High 80% confidence range) and whys these top creators were picked.
3. Explicitly note one trade-off (what was given up) and one risk (what could prove this plan wrong).
4. Invite the manager to push back (e.g., cut budget, swap a creator, or approve).
"""
    for attempt in range(3):
        try:
            resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
            return resp.text
        except Exception as e:
            if "503" in str(e) and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise e



# --- MAIN WORKSPACE ---
st.title("AI Campaign Planning Co-Pilot")
st.caption("Describe your campaign goal and budget in plain English—no forms or filters needed.")

# Display conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Show current structured plan if one exists
if st.session_state.current_plan is not None and not st.session_state.current_plan.empty:
    plan_df = st.session_state.current_plan
    spent = st.session_state.total_spent
    budget = st.session_state.state["budget"]

    st.subheader("Current Recommended Spending Plan")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Allocated Budget (Simulated)", f"₹{spent:,.0f}", f"of ₹{budget:,.0f}")
    c2.metric("Creators Backed", f"{len(plan_df)}")
    c3.metric("Expected Views (Mid)", f"{plan_df['exp_views_mid'].sum():,.0f}")
    c4.metric(
        "80% Confidence Range",
        f"{plan_df['exp_views_low'].sum()/1e6:.2f}M – {plan_df['exp_views_high'].sum()/1e6:.2f}M",
    )

    display_df = plan_df[
        ["creator_id", "topic", "trend", "audit", "posts", "spend_inr", "exp_views_low", "exp_views_mid", "exp_views_high", "resolution_note"]
    ].rename(columns={
        "creator_id": "Creator",
        "topic": "Topic",
        "trend": "Trend Scout",
        "audit": "Campaign Auditor",
        "posts": "Posts",
        "spend_inr": "Spend (₹, Sim.)",
        "exp_views_low": "Views (Low)",
        "exp_views_mid": "Views (Mid)",
        "exp_views_high": "Views (High)",
        "resolution_note": "Agent Decision",
    })
    st.dataframe(
    plan_df,
    hide_index=True,
    use_container_width=True,
    column_config={
        "creator_id": st.column_config.TextColumn("Creator"),
        "posts": st.column_config.NumberColumn("Posts", format="%d"),
        "total_cost": st.column_config.NumberColumn("Budget (₹)", format="₹%,d"),
        "pred_p50": st.column_config.NumberColumn("Est. Views / Post", format="%,d"),
        "total_p50": st.column_config.NumberColumn("Total Est. Views", format="%,d"),
    },
)
    c1, c2 = st.columns([1.3, 1])
    c1.plotly_chart(plot_confidence_chart(plan_df), use_container_width=True)
    c2.plotly_chart(plot_budget_donut(plan_df), use_container_width=True)

# Chat input
user_input = st.chat_input(
    'Try: "We are launching an AI & Python bootcamp for college students with 10 lakh"'
)

if user_input:
    if not api_key:
        st.error("Please paste your free Gemini API key in the left sidebar first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    client = genai.Client(api_key=api_key)

    with st.spinner("Consulting Trend Scout, Influencer Intel, and Campaign Auditor..."):
        try:
            parsed = parse_manager_intent(user_input, st.session_state.state, client)
            st.session_state.state.update({
                "budget": int(parsed.get("budget") or st.session_state.state["budget"]),
                "preferred_topics": parsed.get("preferred_topics", []),
                "exclude_creators": parsed.get("exclude_creators", []),
                "include_creators": parsed.get("include_creators", []),
                "goal_summary": parsed.get("goal_summary", ""),
            })

            plan_df, spent = build_campaign_plan(
                master_df,
                budget=st.session_state.state["budget"],
                preferred_topics=st.session_state.state["preferred_topics"],
                exclude_creators=st.session_state.state["exclude_creators"],
                include_creators=st.session_state.state["include_creators"],
            )
            st.session_state.current_plan = plan_df
            st.session_state.total_spent = spent

            reply = generate_grounded_explanation(
                user_input,
                st.session_state.state,
                plan_df,
                spent,
                parsed.get("asked_creator"),
                client,
            )
            st.session_state.messages.append({"role": "assistant", "content": reply})
            st.rerun()
        except Exception as e:
            st.error(f"Error: {e}")