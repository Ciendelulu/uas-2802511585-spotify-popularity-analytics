"""Spotify popularity: predictive analytics dashboard.

Run from the repository root:
    streamlit run dashboard/app.py
"""
import streamlit as st

from components.ui import load_css

st.set_page_config(page_title="Can sound predict popularity?", page_icon="🎧", layout="wide",
                   initial_sidebar_state="expanded")
load_css()

pages = {
    "Summary": [
        st.Page("pages/overview.py", title="Executive overview", icon=":material/space_dashboard:", default=True),
    ],
    "Data": [
        st.Page("pages/explorer.py", title="Dataset explorer", icon=":material/library_music:"),
        st.Page("pages/data_quality.py", title="Data quality", icon=":material/rule:"),
    ],
    "Analysis": [
        st.Page("pages/eda.py", title="Exploratory analysis", icon=":material/insights:"),
        st.Page("pages/statistics.py", title="Statistical insights", icon=":material/functions:"),
        st.Page("pages/modeling.py", title="Predictive analytics", icon=":material/model_training:"),
    ],
    "Decisions": [
        st.Page("pages/decision.py", title="Decision simulator", icon=":material/tune:"),
        st.Page("pages/recommendations.py", title="Recommendations", icon=":material/lightbulb:"),
    ],
}
nav = st.navigation(pages)

with st.sidebar:
    st.markdown(
        '<div class="pa-side-foot">Spotify Tracks Dataset (114,000 rows, BSD licence) · '
        'popularity snapshot c. 2022–23<br>Enterprise Analytics (ISYS6933003) · UAS · LA18<br>'
        'Daniel Ferdian Prasetyo · 2802511585</div>', unsafe_allow_html=True)

nav.run()
