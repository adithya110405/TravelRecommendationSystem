"""
✈️ Tourism Experience Analytics
Main Streamlit Application
"""

import streamlit as st
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

st.set_page_config(
    page_title="Tourism Analytics",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0f23 0%, #1a1a2e 50%, #16213e 100%);
    border-right: 1px solid rgba(108,99,255,0.3);
  }
  [data-testid="stSidebar"] * { color: #e0e0f0 !important; }
  [data-testid="stSidebar"] .stRadio label {
    padding: 8px 12px !important; border-radius: 8px !important;
    cursor: pointer !important; transition: background 0.2s !important;
  }
  [data-testid="stSidebar"] .stRadio label:hover { background: rgba(108,99,255,0.2) !important; }
  .main .block-container { padding-top: 2rem; padding-bottom: 2rem; }
  .stButton>button {
    background: linear-gradient(135deg, #6C63FF, #3ecfcf) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; font-weight: 600 !important;
    padding: 10px 24px !important; transition: transform 0.15s, box-shadow 0.15s !important;
  }
  .stButton>button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(108,99,255,0.4) !important;
  }
  .stTabs [data-baseweb="tab-list"] { gap: 6px; background: transparent; }
  .stTabs [data-baseweb="tab"] { border-radius: 8px; font-weight: 600; }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #6C63FF, #3ecfcf) !important;
    color: white !important;
  }
  [data-testid="stMetric"] {
    background: rgba(108,99,255,0.1); border-radius: 10px;
    padding: 12px; border: 1px solid rgba(108,99,255,0.2);
  }
  details {
    border: 1px solid rgba(108,99,255,0.3) !important;
    border-radius: 10px !important; background: rgba(108,99,255,0.05) !important;
  }
  .stSelectbox > div > div { border-radius: 8px; border-color: rgba(108,99,255,0.4) !important; }
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: #1a1a2e; }
  ::-webkit-scrollbar-thumb { background: #6C63FF; border-radius: 10px; }
  #MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

PAGES = {
    "🏠  Overview Dashboard": "home",
    "📊  Exploratory Analysis": "eda",
    "📈  Predict Rating": "regression",
    "🎯  Predict Visit Mode": "classification",
    "🌟  Recommendations": "recommendation",
    "💡  Business Insights": "insights",
    "🗄️  Data Explorer": "data_explorer",
}

with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:20px 0 10px 0;">
      <div style="font-size:3rem;">✈️</div>
      <div style="font-size:1.3rem;font-weight:800;color:#6C63FF;">Tourism Analytics</div>
      <div style="font-size:0.75rem;color:#888;margin-top:4px;">Experience Intelligence Platform</div>
    </div>
    <hr style="border-color:rgba(108,99,255,0.3);margin:10px 0 20px 0;">
    """, unsafe_allow_html=True)

    if "current_page" not in st.session_state:
        st.session_state.current_page = "🏠  Overview Dashboard"

    for page_name in PAGES.keys():
        is_active = st.session_state.current_page == page_name
        btn_style = "background:linear-gradient(135deg,#6C63FF,#3ecfcf);border-radius:8px;" if is_active else "background:transparent;border-radius:8px;"
        if st.button(page_name, key=f"nav_{page_name}",
                     use_container_width=True,
                     type="primary" if is_active else "secondary"):
            st.session_state.current_page = page_name
            st.rerun()

    st.markdown("""
    <hr style="border-color:rgba(108,99,255,0.3);margin:20px 0 16px 0;">
    <div style="font-size:0.75rem;color:#666;text-align:center;">
      <b style="color:#6C63FF;">Dataset</b><br>
      52,930 transactions · 33,530 users<br>
      1,698 attractions · 5 visit modes<br><br>
      <b style="color:#3ecfcf;">Models</b><br>
      Random Forest · Gradient Boosting<br>
      SVD Collaborative Filtering<br>
      Content-Based Filtering
    </div>
    """, unsafe_allow_html=True)

page_key = PAGES[st.session_state.current_page]

if page_key == "home":
    from src.home import render
elif page_key == "eda":
    from src.eda import render
elif page_key == "regression":
    from src.regression import render
elif page_key == "classification":
    from src.classification import render
elif page_key == "recommendation":
    from src.recommendation import render
elif page_key == "insights":
    from src.insights import render
elif page_key == "data_explorer":
    from src.data_explorer import render

render()
