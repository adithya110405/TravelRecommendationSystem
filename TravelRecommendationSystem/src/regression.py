"""
📈 Regression – Predict Attraction Rating
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from utils.data_loader import get_master_df, get_lookup_tables
from utils.ml_models import train_regression_model, predict_rating
from utils.charts import feature_importance_chart, TEMPLATE


def render():
    st.markdown("## 📈 Predict Attraction Rating")
    st.markdown("Estimate the rating a user would give to a tourist attraction based on their profile and visit details.")

    with st.spinner("Loading data & training model..."):
        df = get_master_df()
        tables = get_lookup_tables()
        model, metrics, fi, feature_cols = train_regression_model(df)

    # ── Model Metrics ─────────────────────────────────────────
    with st.expander("📊 Model Performance Metrics", expanded=True):
        c1, c2, c3 = st.columns(3)
        for col, k, v, color in [
            (c1, "R² Score", metrics["R2"], "#6C63FF"),
            (c2, "RMSE", metrics["RMSE"], "#FF6584"),
            (c3, "MSE", metrics["MSE"], "#3ECFCF"),
        ]:
            col.markdown(f"""
            <div style="background:linear-gradient(135deg,{color},{color}99);
                        border-radius:10px;padding:16px;text-align:center;">
              <div style="color:rgba(255,255,255,0.8);font-size:0.85rem;">{k}</div>
              <div style="color:white;font-size:1.6rem;font-weight:700;">{v}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("🎯 Predict a Rating")

    item_df   = tables["item"]
    atype_df  = tables["atype"]
    cont_df   = tables["continent"]
    region_df = tables["region"]
    country_df= tables["country"]
    city_df   = tables["city"]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 👤 User Profile")
        cont_opts = dict(zip(cont_df["Continent"], cont_df["ContinentId"]))
        sel_cont = st.selectbox("Continent", list(cont_opts.keys()), key="reg_cont")
        cont_id = cont_opts[sel_cont]

        filt_reg = region_df[region_df["ContinentId"] == cont_id]
        if filt_reg.empty: filt_reg = region_df
        reg_opts = dict(zip(filt_reg["Region"], filt_reg["RegionId"]))
        sel_reg = st.selectbox("Region", list(reg_opts.keys()), key="reg_reg")
        reg_id = reg_opts[sel_reg]

        filt_cntry = country_df[country_df["RegionId"] == reg_id]
        if filt_cntry.empty: filt_cntry = country_df
        cntry_opts = dict(zip(filt_cntry["Country"], filt_cntry["CountryId"]))
        sel_cntry = st.selectbox("Country", list(cntry_opts.keys()), key="reg_cntry")
        cntry_id = cntry_opts[sel_cntry]

        filt_city = city_df[city_df["CountryId"] == cntry_id]
        if filt_city.empty: filt_city = city_df.head(50)
        city_opts = dict(zip(filt_city["CityName"], filt_city["CityId"]))
        sel_city = st.selectbox("City", list(city_opts.keys()), key="reg_city")
        city_id = city_opts[sel_city]

    with col2:
        st.markdown("#### 🏛️ Attraction & Visit Details")
        atype_opts = dict(zip(atype_df["AttractionType"], atype_df["AttractionTypeId"]))
        sel_atype = st.selectbox("Attraction Type", list(atype_opts.keys()), key="reg_atype")
        atype_id = atype_opts[sel_atype]

        filt_items = item_df[item_df["AttractionTypeId"] == atype_id]
        if filt_items.empty: filt_items = item_df
        attr_opts = dict(zip(filt_items["Attraction"], filt_items["AttractionId"]))
        sel_attr = st.selectbox("Attraction", list(attr_opts.keys()), key="reg_attr")
        attr_id = attr_opts[sel_attr]

        # Future years for prediction
        YEARS = list(range(2018, 2031))
        visit_year = st.selectbox("Visit Year", YEARS, index=YEARS.index(2025), key="reg_year")

        month_map = {1:"January",2:"February",3:"March",4:"April",5:"May",6:"June",
                     7:"July",8:"August",9:"September",10:"October",11:"November",12:"December"}
        sel_month_name = st.selectbox("Visit Month", list(month_map.values()), key="reg_month")
        visit_month = [k for k,v in month_map.items() if v == sel_month_name][0]

    if st.button("🔮 Predict Rating", type="primary", use_container_width=True):
        pred = predict_rating(model, feature_cols, visit_year, visit_month,
                              attr_id, atype_id, cont_id, reg_id, cntry_id, city_id)

        stars = "⭐" * int(round(pred))
        color = "#4CAF50" if pred >= 4 else ("#FFC107" if pred >= 3 else "#F44336")

        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#1e1e2e,#2a2a3e);
                    border-radius:16px;padding:30px;text-align:center;
                    border:2px solid {color};margin-top:20px;">
          <div style="color:#aaa;font-size:1rem;">Predicted Rating for</div>
          <div style="color:white;font-size:1.4rem;font-weight:700;margin:6px 0;">{sel_attr}</div>
          <div style="font-size:2rem;">{stars}</div>
          <div style="color:{color};font-size:3rem;font-weight:900;">{pred} / 5.0</div>
          <div style="color:#aaa;font-size:0.85rem;margin-top:8px;">
            Predicted for {sel_month_name} {visit_year} · {sel_cont} user visiting {sel_cntry}
          </div>
        </div>
        """, unsafe_allow_html=True)

        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=pred,
            domain={"x":[0,1],"y":[0,1]},
            title={"text":"Predicted Rating","font":{"size":18,"color":"white"}},
            gauge={
                "axis":{"range":[1,5],"tickcolor":"white"},
                "bar":{"color":color},
                "steps":[
                    {"range":[1,2],"color":"#4a1942"},
                    {"range":[2,3],"color":"#7b2d8b"},
                    {"range":[3,4],"color":"#9c6fd6"},
                    {"range":[4,5],"color":"#6C63FF"},
                ],
                "threshold":{"line":{"color":"white","width":4},"thickness":0.75,"value":pred}
            },
            number={"font":{"color":"white"}},
        ))
        gauge.update_layout(template=TEMPLATE, height=260,
                            paper_bgcolor="rgba(0,0,0,0)", font_color="white")
        st.plotly_chart(gauge, use_container_width=True)

        # Year-wise prediction trend
        st.markdown("#### 📅 Rating Trend Prediction (2024–2030)")
        future_preds = []
        for yr in range(2024, 2031):
            p = predict_rating(model, feature_cols, yr, visit_month,
                               attr_id, atype_id, cont_id, reg_id, cntry_id, city_id)
            future_preds.append({"Year": yr, "Predicted Rating": p})
        trend_df = pd.DataFrame(future_preds)
        fig_trend = px.line(trend_df, x="Year", y="Predicted Rating",
                            markers=True, title=f"Predicted Rating Trend – {sel_attr}",
                            template=TEMPLATE, color_discrete_sequence=["#6C63FF"],
                            range_y=[1, 5])
        fig_trend.update_traces(line_width=3, marker_size=10)
        st.plotly_chart(fig_trend, use_container_width=True)

    st.markdown("---")
    st.subheader("🔍 Feature Importance")
    st.plotly_chart(feature_importance_chart(fi, "Feature Importance – Rating Prediction"),
                    use_container_width=True)

    st.markdown("---")
    st.subheader("📊 Historical Ratings Explorer")
    if "AttractionType" in df.columns:
        sel_explore = st.selectbox("Select Attraction Type",
                                    sorted(df["AttractionType"].dropna().unique()))
        explore_df = df[df["AttractionType"] == sel_explore]
        fig2 = px.histogram(explore_df, x="Rating", nbins=10,
                            title=f"Rating Distribution – {sel_explore}",
                            template=TEMPLATE, color_discrete_sequence=["#6C63FF"])
        st.plotly_chart(fig2, use_container_width=True)
