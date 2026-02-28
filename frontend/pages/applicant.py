import streamlit as st
import requests
import matplotlib.pyplot as plt
import io
import pandas as pd

def show_apply_page(api_url: str):
    st.subheader("📋 Apply for Loan")
    
    with st.form("loan_application_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.slider("Age", 18, 80, 35)
            monthly_income = st.number_input("Monthly Income ($)", min_value=0, value=5000)
            loan_amount = st.number_input("Loan Amount Requested ($)", min_value=1000, value=25000)
            loan_term_months = st.selectbox("Loan Term (Months)", [12, 24, 36, 48, 60])
            employment_years = st.slider("Years of Employment", 0, 40, 5)
            
        with col2:
            existing_loans = st.number_input("Number of Existing Loans", min_value=0, value=0)
            education_level = st.selectbox("Education Level", ["Secondary", "Graduate", "Postgraduate"])
            property_ownership = st.radio("Property Ownership", ["Owned", "Rented", "Neither"])
            gender = st.selectbox("Gender", ["Male", "Female", "Other", "Prefer not to say"])
            area_type = st.radio("Area Type", ["Urban", "Semi-Urban", "Rural"])
            
        submitted = st.form_submit_button("Submit Application")
        
        if submitted:
            # Map categorical variables into simple feature numbers for the mock model
            # Real applications do one-hot encoding on backend, we just send text forward.
            payload = {
                "features": {
                    "age": age,
                    "income": monthly_income,
                    "loan_amount": loan_amount,
                    "loan_term": loan_term_months,
                    "credit_score": 750,  # Adding credit score natively to features for mock completeness
                    "employment_years": employment_years,
                    "existing_loans": existing_loans,
                    "monthly_expenses": monthly_income * 0.4, # Mock
                    "property_value": loan_amount * 1.5,
                    "education_level": {"Secondary": 12, "Graduate": 16, "Postgraduate": 18}[education_level]
                }
            }
            
            headers = {"Authorization": f"Bearer {st.session_state['token']}"}
            
            with st.spinner("Analyzing application..."):
                try:
                    # Normally POST to /predict/single 
                    # Right now we use mock response because API predicts isn't built yet
                    
                    # Mock Response simulating the backend prediction engine
                    mock_response = {
                        "id": "123e4567-e89b-12d3-a456-426614174000",
                        "applicant_id": "987e6543-e21b-34d5-a654-426614174000",
                        "final_score": 0.35,  # Lower is better risk
                        "decision": "APPROVED",
                        "tabular_score": 0.40,
                        "temporal_score": 0.30,
                        "relational_score": 0.20,
                        "shap_values": {
                            "income": -0.15,
                            "loan_amount": 0.08,
                            "credit_score": -0.10,
                            "employment_years": -0.05,
                            "age": 0.01,
                            "existing_loans": 0.04,
                            "monthly_expenses": 0.03,
                            "property_value": -0.02,
                            "education_level": -0.01,
                            "loan_term": 0.02
                        },
                        "processing_time_ms": 14.5,
                        "created_at": "2026-02-28T12:00:00Z"
                    }
                    
                    # Store in session state for My Results page
                    st.session_state["predictions"].append(mock_response)
                    display_results(mock_response)
                    
                except Exception as e:
                    st.error(f"Error connecting to backend: {e}")

def show_results_page(api_url: str):
    st.subheader("📊 My Loan Results")
    st.write("A history of your past loan applications and their prediction results.")
    
    if not st.session_state["predictions"]:
        st.info("You have no past loan applications.")
        return
        
    for index, pred in enumerate(reversed(st.session_state["predictions"])):
        with st.expander(f"Application Result - {pred.get('decision')} | ({pred.get('created_at', 'Unknown Date')})"):
            display_results(pred)

def display_results(result_dict: dict):
    # 1. Decision Status
    decision = result_dict.get("decision", "UNDER REVIEW")
    color = "green" if decision == "APPROVED" else "red" if decision == "REJECTED" else "orange"
    st.markdown(f"<h2 style='text-align: center; color: {color};'>{decision}</h2>", unsafe_allow_html=True)
    
    # 2. Risk Score and columns
    final_score = result_dict.get("final_score", 0.0)
    delta = round(0.5 - final_score, 3) # Distance from 0.5 boundary
    
    st.metric(label="Overall Risk Score", value=f"{final_score:.3f}", delta=f"{delta} (Distance to 0.5 threshold)")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Tabular Score", f"{result_dict.get('tabular_score', 0):.3f}")
    col2.metric("Temporal Score", f"{result_dict.get('temporal_score', 0):.3f}")
    col3.metric("Relational Score", f"{result_dict.get('relational_score', 0):.3f}")
    
    # 3. SHAP Waterfall plot using matplotlib
    shap_vals = result_dict.get("shap_values", {})
    if shap_vals:
        st.write("### Decision Factors")
        
        # We need to sort by magnitude for top 10
        sorted_shap = sorted(shap_vals.items(), key=lambda x: abs(x[1]))[-10:]
        labels = [x[0] for x in sorted_shap]
        values = [x[1] for x in sorted_shap]
        colors = ['red' if x > 0 else 'green' for x in values] # Red for +risk, green for -risk
        
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(labels, values, color=colors)
        ax.set_xlabel('SHAP Value (Impact on Risk)')
        ax.set_title('Top 10 Feature Impacts')
        
        # Save to buffer
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches='tight')
        st.pyplot(fig)
        
        # 4. Top factors table
        df = pd.DataFrame(sorted_shap, columns=['Feature', 'Impact'])
        df['Direction'] = df['Impact'].apply(lambda x: 'Increases Risk' if x > 0 else 'Decreases Risk')
        st.dataframe(df.sort_values(by='Impact', key=abs, ascending=False))
