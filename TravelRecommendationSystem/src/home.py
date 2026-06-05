"""
🏠 Home Page – Tourism Experience Analytics
"""

import streamlit as st
import pandas as pd
from utils.data_loader import get_master_df, get_lookup_tables
from utils.charts import (rating_distribution, visit_mode_pie, monthly_trend,
                           continent_visits, yearly_trend, country_visit_map)


def render():
    st.markdown("""
    <div style="background:linear-gradient(135deg,#6C63FF,#3ecfcf);
                padding:40px 30px;border-radius:16px;margin-bottom:30px;
                text-align:center;">
      <h1 style="color:white;font-size:2.8rem;margin:0;">✈️ Tourism Experience Analytics</h1>
      <p style="color:rgba(255,255,255,0.85);font-size:1.15rem;margin-top:10px;">
        Discover Insights · Predict Behavior · Get Personalized Recommendations
      </p>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("Loading data..."):
        df = get_master_df()
        tables = get_lookup_tables()

    # ── KPI Cards ─────────────────────────────────────────────
    total_visits = len(df)
    unique_users = df["UserId"].nunique()
    unique_attractions = df["AttractionId"].nunique()
    avg_rating = df["Rating"].mean()

    c1, c2, c3, c4 = st.columns(4)
    kpi_style = """
        background:linear-gradient(135deg,{bg1},{bg2});border-radius:12px;
        padding:20px;text-align:center;box-shadow:0 4px 15px rgba(0,0,0,0.2);
    """
    for col, label, val, bg1, bg2 in [
        (c1, "Total Visits", f"{total_visits:,}", "#6C63FF", "#8B85FF"),
        (c2, "Unique Users", f"{unique_users:,}", "#FF6584", "#FF8FA3"),
        (c3, "Attractions", f"{unique_attractions:,}", "#3ECFCF", "#5DE0E0"),
        (c4, "Avg Rating", f"⭐ {avg_rating:.2f}", "#F7B731", "#FFC94D"),
    ]:
        col.markdown(f"""
        <div style="{kpi_style.format(bg1=bg1, bg2=bg2)}">
          <div style="color:rgba(255,255,255,0.8);font-size:0.85rem;">{label}</div>
          <div style="color:white;font-size:1.8rem;font-weight:700;">{val}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts Row 1 ──────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(rating_distribution(df), use_container_width=True)
    with c2:
        st.plotly_chart(visit_mode_pie(df, tables["mode"]), use_container_width=True)

    # ── Monthly Trend ─────────────────────────────────────────
    st.plotly_chart(monthly_trend(df), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig = continent_visits(df, tables["continent"])
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.plotly_chart(yearly_trend(df), use_container_width=True)

    # ── World Map ─────────────────────────────────────────────
    st.subheader("🗺️ Global Attraction Visits")
    fig_map = country_visit_map(df)
    if fig_map:
        st.plotly_chart(fig_map, use_container_width=True)

    # ── Quick Stats Table ─────────────────────────────────────
    st.subheader("📊 Quick Data Overview")
    tab1, tab2, tab3 = st.tabs(["Top Countries (Users)", "Top Attraction Types", "Recent Transactions"])

    with tab1:
        if "UserCountry" in df.columns:
            top_c = df["UserCountry"].value_counts().head(15).reset_index()
            top_c.columns = ["Country", "Users"]
            st.dataframe(top_c, use_container_width=True)

    with tab2:
        if "AttractionType" in df.columns:
            top_t = df.groupby("AttractionType").agg(
                Visits=("TransactionId","count"),
                AvgRating=("Rating","mean")
            ).round(2).sort_values("Visits", ascending=False).head(15).reset_index()
            st.dataframe(top_t, use_container_width=True)

    with tab3:
        st.dataframe(df[["TransactionId","UserId","VisitYear","VisitMonth",
                          "VisitModeName","Attraction","AttractionType",
                          "AttractionCity","AttractionCountry","Rating"]
                         ].dropna().head(30), use_container_width=True)
