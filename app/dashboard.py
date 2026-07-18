import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

def render_dashboard_page():
    st.title("📈 Model Monitoring & Analytics Dashboard")
    st.markdown("Analyze historical transaction data, fraud trends, and model performance.")
    
    data_path = '../data/raw/creditcard.csv'
    
    if os.path.exists(data_path):
        try:
            df = pd.read_csv(data_path, nrows=50000)
            
            total_tx = len(df)
            fraud_tx = df['Class'].sum()
            fraud_pct = (fraud_tx / total_tx) * 100
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Transactions Analyzed", f"{total_tx:,}")
            col2.metric("Detected Frauds", f"{fraud_tx:,}")
            col3.metric("Fraud Rate", f"{fraud_pct:.3f}%")
            
            st.markdown("---")
            
            col_chart1, col_chart2 = st.columns(2)
            
            with col_chart1:
                st.subheader("Transaction Class Distribution")
                class_counts = df['Class'].value_counts().reset_index()
                class_counts.columns = ['Class', 'Count']
                class_counts['Class_Label'] = class_counts['Class'].map({0: 'Normal', 1: 'Fraud'})
                
                fig = px.pie(class_counts, values='Count', names='Class_Label', 
                             color='Class_Label', color_discrete_map={'Normal':'#28a745', 'Fraud':'#dc3545'},
                             hole=0.4)
                st.plotly_chart(fig, use_container_width=True)
                
            with col_chart2:
                st.subheader("Transaction Amount Distribution")
                amounts = df[df['Amount'] > 0]['Amount']
                fig = px.histogram(amounts, x='Amount', nbins=50, log_y=True, 
                                   color_discrete_sequence=['#17a2b8'])
                fig.update_layout(xaxis_title="Amount ($)", yaxis_title="Log Count")
                st.plotly_chart(fig, use_container_width=True)
                
        except Exception as e:
            st.error(f"Error loading dashboard data: {e}")
    else:
        st.info("Raw dataset not found. Download the Kaggle dataset to `data/raw/creditcard.csv` to view analytics.")

    st.markdown("---")
    st.subheader("Model Performance & Diagnostics")
    
    col_img1, col_img2 = st.columns(2)
    
    with col_img1:
        st.markdown("**ROC Curve**")
        roc_path = '../reports/xgboost_roc_curve.png'
        if os.path.exists(roc_path):
            st.image(roc_path, use_column_width=True)
        else:
            # Fallback for dynamic name
            import glob
            files = glob.glob('../reports/*_roc_curve.png')
            if files:
                st.image(files[0], use_column_width=True)
            else:
                st.write("Train the model to generate the ROC curve.")
            
    with col_img2:
        st.markdown("**Confusion Matrix**")
        cm_path = '../reports/xgboost_confusion_matrix.png'
        if os.path.exists(cm_path):
            st.image(cm_path, use_column_width=True)
        else:
            import glob
            files = glob.glob('../reports/*_confusion_matrix.png')
            if files:
                st.image(files[0], use_column_width=True)
            else:
                st.write("Train the model to generate the Confusion Matrix.")
            
    st.markdown("---")
    st.subheader("Model Explainability (SHAP)")
    
    col_shap1, col_shap2 = st.columns(2)
    with col_shap1:
        st.markdown("**SHAP Summary Plot**")
        shap_path = '../reports/shap_summary.png'
        if os.path.exists(shap_path):
            st.image(shap_path)
    with col_shap2:
        st.markdown("**Feature Importance**")
        imp_path = '../reports/feature_importance.png'
        if os.path.exists(imp_path):
            st.image(imp_path)
