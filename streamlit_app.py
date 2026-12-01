"""Text Twin Lab — entry point.  Run with:  streamlit run streamlit_app.py"""
import streamlit as st

st.set_page_config(page_title="Text Twin Lab", page_icon=":material/smart_toy:", layout="wide")

pages = {
    "Overview": [
        st.Page("app_pages/1_home.py", title="Home", icon=":material/home:", default=True),
    ],
    "Data & models": [
        st.Page("app_pages/2_dataset.py", title="Dataset", icon=":material/table_chart:"),
        st.Page("app_pages/3_train.py", title="Train models", icon=":material/model_training:"),
        st.Page("app_pages/4_results.py", title="Results", icon=":material/bar_chart:"),
    ],
    "Twin in action": [
        st.Page("app_pages/5_predict.py", title="Predict & compare", icon=":material/chat:"),
        st.Page("app_pages/6_notifications.py", title="Notification demo", icon=":material/smartphone:"),
        st.Page("app_pages/7_email_twin.py", title="Email twin (concept)", icon=":material/mail:", url_path="email-twin"),
    ],
    "About": [
        st.Page("app_pages/8_method.py", title="Method & definitions", icon=":material/menu_book:"),
    ],
}

with st.sidebar:
    st.markdown("### Text Twin Lab")
    st.caption("ITEC 4310 · Applied AI · analytical AI decides, GenAI words")

st.navigation(pages).run()
