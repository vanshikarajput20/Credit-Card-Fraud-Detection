import streamlit as st
import pandas as pd
import requests
import json
import os

API_URL = os.environ.get("API_URL", "http://localhost:8000")

def get_api_status():
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        if response.status_code == 200:
            return True
    except:
        pass
    return False

def render_prediction_page():
    st.title("💳 Fraud Prediction Engine")
    
    if not get_api_status():
        st.error(f"API Backend ({API_URL}) is not running or unreachable. Please start the FastAPI server.")
        st.code("uvicorn api.main:app --reload")
        return

    st.markdown("""
    Evaluate transactions using our machine learning model. You can either enter details manually 
    or upload a CSV for batch processing.
    """)
    
    tab1, tab2 = st.tabs(["Single Transaction", "Batch Upload (CSV)"])
    
    with tab1:
        st.subheader("Manual Entry")
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            with col1:
                time = st.number_input("Time (seconds from start)", min_value=0.0, value=0.0)
                amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=100.0)
            
            with col2:
                v1 = st.number_input("V1 Feature", value=0.0)
                v2 = st.number_input("V2 Feature", value=0.0)
                v3 = st.number_input("V3 Feature", value=0.0)
            
            submit = st.form_submit_button("Analyze Risk")
            
            if submit:
                features = {'Time': time, 'Amount': amount, 'V1': v1, 'V2': v2, 'V3': v3}
                for i in range(4, 29):
                    features[f'V{i}'] = 0.0
                
                try:
                    response = requests.post(f"{API_URL}/predict", json=features)
                    if response.status_code == 200:
                        result = response.json()
                        st.markdown("---")
                        display_risk_card(result['risk_level'], result['fraud_probability'], result['confidence_score'], result['suggested_action'])
                    else:
                        st.error(f"Error from API: {response.text}")
                except Exception as e:
                    st.error(f"Failed to connect to API: {e}")

    with tab2:
        st.subheader("Batch Upload")
        uploaded_file = st.file_uploader("Upload CSV containing transaction data", type=["csv"])
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
            st.write(f"Loaded {len(batch_df)} transactions.")
            
            if st.button("Process Batch"):
                try:
                    records = batch_df.to_dict('records')
                    for r in records:
                        for i in range(1, 29):
                            if f'V{i}' not in r:
                                r[f'V{i}'] = 0.0
                                
                    payload = {"transactions": records}
                    
                    response = requests.post(f"{API_URL}/batch_predict", json=payload)
                    if response.status_code == 200:
                        results = response.json()['predictions']
                        
                        display_df = batch_df.copy()
                        display_df['Fraud_Probability'] = [r['fraud_probability'] for r in results]
                        display_df['Risk_Level'] = [r['risk_level'] for r in results]
                        display_df['Suggested_Action'] = [r['suggested_action'] for r in results]
                        
                        st.success("Batch processing complete!")
                        st.dataframe(display_df[['Time', 'Amount', 'Fraud_Probability', 'Risk_Level', 'Suggested_Action']])
                        
                        csv = display_df.to_csv(index=False).encode('utf-8')
                        st.download_button("Download Results", csv, "predictions.csv", "text/csv")
                    else:
                        st.error(f"Error from API: {response.text}")
                except Exception as e:
                    st.error(f"Error processing batch: {e}")

def display_risk_card(risk_label, proba, confidence, action):
    if risk_label == "LOW RISK":
        color = "#28a745"
    elif risk_label == "MEDIUM RISK":
        color = "#ffc107"
    elif risk_label == "HIGH RISK":
        color = "#fd7e14"
    else:
        color = "#dc3545"
        
    st.markdown(f"""
    <div style="background-color: #2c2f33; padding: 20px; border-radius: 10px; border-left: 10px solid {color}; margin-bottom: 20px;">
        <h2 style="color: {color}; margin-top: 0;">{risk_label}</h2>
        <h4 style="color: #ffffff;">Fraud Probability: {proba:.2%}</h4>
        <p style="color: #aaaaaa;">Confidence Score: {confidence:.2%}</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.subheader("Suggested Actions")
    if risk_label == "LOW RISK":
        st.success(action)
    elif risk_label == "MEDIUM RISK":
        st.warning(action)
    elif risk_label == "HIGH RISK":
        st.error(action)
    else:
        st.error(f"🚨 {action}")
