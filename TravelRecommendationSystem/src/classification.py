"""
🎯 Classification – Predict Visit Mode
"""
import streamlit as st
import pandas as pd
import plotly.express as px
from utils.data_loader import get_master_df, get_lookup_tables
from utils.ml_models import train_classification_model, predict_visit_mode
from utils.charts import feature_importance_chart, proba_bar, model_comparison_chart, TEMPLATE

MODE_EMOJI  = {"Business":"💼","Couples":"💑","Family":"👨‍👩‍👧‍👦","Friends":"👯","Solo":"🧳"}
MODE_COLOR  = {"Business":"#6C63FF","Couples":"#FF6584","Family":"#3ECFCF","Friends":"#F7B731","Solo":"#A8E6CF"}

def render():
    st.markdown("## 🎯 Predict Visit Mode")
    st.markdown("Classify how a user is likely to travel: Business, Family, Couples, Friends, or Solo.")

    with st.spinner("Training classification models..."):
        df = get_master_df()
        tables = get_lookup_tables()
        model, report, comparison, fi, feature_cols = train_classification_model(df)

    mode_df = tables["mode"]
    mode_map = dict(zip(mode_df["VisitModeId"], mode_df["VisitMode"]))

    with st.expander("📊 Model Performance", expanded=True):
        t1, t2 = st.tabs(["Model Comparison", "Classification Report"])
        with t1:
            st.plotly_chart(model_comparison_chart(comparison), use_container_width=True)
        with t2:
            rows = []
            for k, v in report.items():
                if isinstance(v, dict):
                    label = mode_map.get(int(k), k) if str(k).isdigit() else k
                    rows.append({"Class":label,"Precision":round(v["precision"],3),
                                 "Recall":round(v["recall"],3),"F1-Score":round(v["f1-score"],3),
                                 "Support":int(v["support"])})
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.markdown("---")
    st.subheader("🔮 Predict Your Visit Mode")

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
        sel_cont = st.selectbox("Continent", list(cont_opts.keys()), key="cls_cont")
        cont_id = cont_opts[sel_cont]
        filt_reg = region_df[region_df["ContinentId"]==cont_id]
        if filt_reg.empty: filt_reg = region_df
        reg_opts = dict(zip(filt_reg["Region"], filt_reg["RegionId"]))
        sel_reg = st.selectbox("Region", list(reg_opts.keys()), key="cls_reg")
        reg_id = reg_opts[sel_reg]
        filt_cntry = country_df[country_df["RegionId"]==reg_id]
        if filt_cntry.empty: filt_cntry = country_df
        cntry_opts = dict(zip(filt_cntry["Country"], filt_cntry["CountryId"]))
        sel_cntry = st.selectbox("Country", list(cntry_opts.keys()), key="cls_cntry")
        cntry_id = cntry_opts[sel_cntry]
        filt_city = city_df[city_df["CountryId"]==cntry_id]
        if filt_city.empty: filt_city = city_df.head(50)
        city_opts = dict(zip(filt_city["CityName"], filt_city["CityId"]))
        sel_city = st.selectbox("City", list(city_opts.keys()), key="cls_city")
        city_id = city_opts[sel_city]

    with col2:
        st.markdown("#### 🏛️ Attraction & Visit Details")
        atype_opts = dict(zip(atype_df["AttractionType"], atype_df["AttractionTypeId"]))
        sel_atype = st.selectbox("Attraction Type", list(atype_opts.keys()), key="cls_atype")
        atype_id = atype_opts[sel_atype]
        filt_items = item_df[item_df["AttractionTypeId"]==atype_id]
        if filt_items.empty: filt_items = item_df
        attr_opts = dict(zip(filt_items["Attraction"], filt_items["AttractionId"]))
        sel_attr = st.selectbox("Attraction", list(attr_opts.keys()), key="cls_attr")
        attr_id = attr_opts[sel_attr]
        YEARS = list(range(2018, 2031))
        visit_year = st.selectbox("Visit Year", YEARS, index=YEARS.index(2025), key="cls_year")
        month_map = {1:"January",2:"February",3:"March",4:"April",5:"May",6:"June",
                     7:"July",8:"August",9:"September",10:"October",11:"November",12:"December"}
        sel_month = st.selectbox("Visit Month", list(month_map.values()), key="cls_month")
        visit_month = [k for k,v in month_map.items() if v==sel_month][0]

    if st.button("🎯 Classify Visit Mode", type="primary", use_container_width=True):
        pred_name, proba_df = predict_visit_mode(
            model, feature_cols, mode_df, visit_year, visit_month,
            attr_id, atype_id, cont_id, reg_id, cntry_id, city_id)
        emoji = MODE_EMOJI.get(pred_name, "🧳")
        color = MODE_COLOR.get(pred_name, "#6C63FF")
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#1e1e2e,#2a2a3e);
                    border-radius:16px;padding:30px;text-align:center;
                    border:2px solid {color};margin-top:20px;">
          <div style="color:#aaa;font-size:1rem;">Predicted Visit Mode for</div>
          <div style="color:white;font-size:1.3rem;font-weight:700;margin:6px 0;">{sel_attr}</div>
          <div style="font-size:4rem;">{emoji}</div>
          <div style="color:{color};font-size:2.5rem;font-weight:900;">{pred_name}</div>
          <div style="color:#aaa;font-size:0.85rem;margin-top:8px;">{sel_month} {visit_year} · {sel_cntry}</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.plotly_chart(proba_bar(proba_df), use_container_width=True)

    st.markdown("---")
    st.subheader("🔍 Feature Importance")
    st.plotly_chart(feature_importance_chart(fi, "Feature Importance – Visit Mode Classification"),
                    use_container_width=True)

    st.markdown("---")
    st.subheader("📊 Visit Mode Insights")
    df2 = df.copy()
    df2["VisitModeName"] = df2["VisitMode"].map(mode_map)
    c1, c2 = st.columns(2)
    with c1:
        if "UserContinent" in df2.columns:
            agg = df2.groupby(["UserContinent","VisitModeName"]).size().reset_index(name="Count")
            agg = agg[agg["UserContinent"].notna() & agg["VisitModeName"].notna()]
            fig = px.bar(agg, x="UserContinent", y="Count", color="VisitModeName",
                         barmode="stack", title="Visit Mode by Continent", template=TEMPLATE)
            st.plotly_chart(fig, use_container_width=True)
    with c2:
        if "AttractionType" in df2.columns:
            agg2 = df2.groupby(["AttractionType","VisitModeName"]).size().reset_index(name="Count")
            top_types = df2["AttractionType"].value_counts().head(8).index
            agg2 = agg2[agg2["AttractionType"].isin(top_types) & agg2["VisitModeName"].notna()]
            fig = px.bar(agg2, x="AttractionType", y="Count", color="VisitModeName",
                         barmode="group", title="Visit Mode by Attraction Type", template=TEMPLATE)
            fig.update_xaxes(tickangle=35)
            st.plotly_chart(fig, use_container_width=True)
