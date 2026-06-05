"""
💡 Business Insights Page
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from utils.data_loader import get_master_df, get_lookup_tables
from utils.charts import TEMPLATE, PALETTE


def render():
    st.markdown("## 💡 Business Insights & Analytics")
    st.markdown("Actionable insights for tourism agencies, travel platforms, and destination management.")

    with st.spinner("Generating insights..."):
        df = get_master_df()
        tables = get_lookup_tables()

    mode_df = tables["mode"]
    item_df = tables["item"]
    mode_map = dict(zip(mode_df["VisitModeId"], mode_df["VisitMode"]))
    df2 = df.copy()
    df2["VisitModeName"] = df2["VisitMode"].map(mode_map)

    # ── Customer Segmentation ─────────────────────────────────
    st.subheader("👥 Customer Segmentation")

    seg = df2.groupby("VisitModeName").agg(
        TotalVisits=("TransactionId","count"),
        AvgRating=("Rating","mean"),
        UniqueUsers=("UserId","nunique"),
        UniqueAttractions=("AttractionId","nunique"),
    ).reset_index().round(2)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(seg, x="VisitModeName", y="TotalVisits", color="VisitModeName",
                     color_discrete_sequence=PALETTE,
                     title="Total Visits by Segment", template=TEMPLATE)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.scatter(seg, x="TotalVisits", y="AvgRating", size="UniqueUsers",
                         color="VisitModeName", text="VisitModeName",
                         title="Segment: Visits vs Rating vs Users",
                         template=TEMPLATE, color_discrete_sequence=PALETTE)
        fig.update_traces(textposition="top center")
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(seg, use_container_width=True)

    # ── Hotspot Analysis ──────────────────────────────────────
    st.markdown("---")
    st.subheader("🔥 Tourism Hotspots")

    if "AttractionCountry" in df2.columns and "AttractionType" in df2.columns:
        agg = df2.groupby(["AttractionCountry","AttractionType"]).agg(
            Visits=("TransactionId","count"),
            AvgRating=("Rating","mean"),
        ).reset_index()
        top_countries = df2["AttractionCountry"].value_counts().head(8).index
        agg_top = agg[agg["AttractionCountry"].isin(top_countries)]

        fig = px.treemap(agg_top, path=["AttractionCountry","AttractionType"],
                         values="Visits", color="AvgRating",
                         color_continuous_scale="RdYlGn",
                         title="Tourism Hotspots by Country & Type",
                         template=TEMPLATE)
        st.plotly_chart(fig, use_container_width=True)

    # ── Seasonality Insights ──────────────────────────────────
    st.markdown("---")
    st.subheader("📅 Seasonality & Peak Periods")

    month_map_n = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                   7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}

    if "VisitModeName" in df2.columns:
        sea = df2.groupby(["VisitMonth","VisitModeName"]).size().reset_index(name="Visits")
        sea["Month"] = sea["VisitMonth"].map(month_map_n)
        fig = px.line(sea, x="Month", y="Visits", color="VisitModeName",
                      markers=True, title="Monthly Visits by Visit Mode",
                      template=TEMPLATE)
        st.plotly_chart(fig, use_container_width=True)

    # ── User Loyalty ──────────────────────────────────────────
    st.markdown("---")
    st.subheader("🔄 User Retention & Loyalty")

    user_visits = df2.groupby("UserId").agg(
        TotalVisits=("TransactionId","count"),
        AvgRating=("Rating","mean"),
        UniqueAttractions=("AttractionId","nunique"),
    ).reset_index()

    visit_bins = pd.cut(user_visits["TotalVisits"],
                        bins=[0,1,3,6,10,50,1000],
                        labels=["1","2-3","4-6","7-10","11-50","50+"])
    user_visits["VisitTier"] = visit_bins
    tier_agg = user_visits.groupby("VisitTier", observed=True).agg(
        Users=("UserId","count"),
        AvgRating=("AvgRating","mean"),
    ).reset_index()

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(tier_agg, x="VisitTier", y="Users", color="Users",
                     color_continuous_scale="Viridis",
                     title="Users by Number of Visits (Loyalty Tiers)",
                     template=TEMPLATE)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.histogram(user_visits, x="TotalVisits", nbins=30,
                           title="Visit Frequency Distribution",
                           template=TEMPLATE, color_discrete_sequence=["#6C63FF"])
        st.plotly_chart(fig, use_container_width=True)

    # ── Key Recommendations ───────────────────────────────────
    st.markdown("---")
    st.subheader("📌 Key Business Recommendations")

    insights = [
        ("🎯 Target Family Segment", "Family visitors represent a high-engagement segment. Offering family-friendly packages with bundled attractions can boost conversion rates."),
        ("💑 Couples Experiences", "Couples tend to rate attractions higher. Create curated romantic experiences and honeymoon packages for top-rated destinations."),
        ("📅 Peak Season Optimization", "Identify peak months per region and prepare infrastructure, staffing, and promotions accordingly to maximize revenue."),
        ("🌍 Emerging Markets", "Analyze regions with growing visit counts to identify untapped markets for targeted marketing campaigns."),
        ("⭐ Quality Focus", "Attractions with lower average ratings should be investigated for service improvements to boost customer satisfaction."),
        ("🔄 Repeat Visitor Rewards", "Implement loyalty programs for users with multiple visits to increase retention and lifetime value."),
    ]
    for i in range(0, len(insights), 2):
        c1, c2 = st.columns(2)
        for col, (title, desc) in zip([c1, c2], insights[i:i+2]):
            col.markdown(f"""
            <div style="background:linear-gradient(135deg,#1e1e2e,#2a2a3e);
                        border-radius:12px;padding:20px;margin-bottom:12px;
                        border-left:4px solid #6C63FF;">
              <div style="color:#6C63FF;font-size:1rem;font-weight:700;">{title}</div>
              <div style="color:#ccc;font-size:0.9rem;margin-top:8px;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
