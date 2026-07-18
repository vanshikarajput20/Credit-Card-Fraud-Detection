import streamlit as st
from prediction import render_prediction_page
from dashboard import render_dashboard_page

st.set_page_config(
    page_title="Credit Card Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    st.sidebar.title("Navigation")
    st.sidebar.image("https://img.icons8.com/color/96/000000/shield.png", width=64)
    st.sidebar.markdown("---")
    
    pages = ["Home", "Fraud Prediction", "Analytics Dashboard", "About"]
    selection = st.sidebar.radio("Go to", pages)
    
    st.sidebar.markdown("---")
    st.sidebar.info(
        "**Credit Card Fraud Detection System**\n\n"
        "A production-grade machine learning application to predict fraudulent transactions in real-time."
    )

    if selection == "Home":
        render_home_page()
    elif selection == "Fraud Prediction":
        render_prediction_page()
    elif selection == "Analytics Dashboard":
        render_dashboard_page()
    elif selection == "About":
        render_about_page()

def render_home_page():
    st.title("🛡️ Credit Card Fraud Detection System")
    st.markdown("""
    Welcome to the Credit Card Fraud Detection System. This tool empowers financial institutions to 
    detect and prevent fraudulent transactions in real-time using state-of-the-art machine learning models.
    
    ### System Capabilities
    - **Real-Time Prediction**: Input transaction details manually or upload bulk CSVs for instant risk assessment.
    - **Advanced Analytics**: View historical trends, model performance, and data distributions on the Dashboard.
    - **Explainable AI (XAI)**: Understand *why* a transaction was flagged using SHAP feature importance.
    
    ### How to use
    Navigate using the sidebar to either predict a new transaction or view analytics.
    """)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("📊 **High Accuracy**\n\nAchieves ROC-AUC > 0.97 across highly imbalanced data.")
    with col2:
        st.warning("⚡ **Real-time**\n\nPredictions generated in under 100ms per transaction.")
    with col3:
        st.success("🔍 **Explainable**\n\nPowered by SHAP to provide transparency on every flag.")

def render_about_page():
    st.title("ℹ️ About the Project")
    st.markdown("""
    This project was built to demonstrate a production-ready Machine Learning pipeline for Fintech.
    
    **Architecture:**
    - **Data Pipeline**: Custom preprocessing handling missing values, duplicates, and scaling.
    - **Class Imbalance**: Mitigated using SMOTE (Synthetic Minority Over-sampling Technique).
    - **Modeling**: Trained using XGBoost / LightGBM.
    - **Deployment**: Streamlit.
    
    Built for scale, security, and transparency.
    """)

if __name__ == "__main__":
    main()
