import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import time

def show_admin_page(api_url: str):
    st.title("🔧 Admin Dashboard")
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Overview", "Applications", "Fairness Report", "Batch Scoring", "System Benchmarks"
    ])
    
    # --- Tab 1: Overview ---
    with tab1:
        st.header("Overview")
        
        # We will mock the GET /admin/stats data since backend admin isn't built yet
        mock_stats = {
            "Total Applications": 1450,
            "Approval Rate %": 68.5,
            "Avg Risk Score": 0.32,
            "Avg Processing Time ms": 12.4
        }
        
        if st.button("Auto-refresh data"):
            st.success("Data refreshed!")
            
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Applications", mock_stats["Total Applications"])
        col2.metric("Approval Rate %", f"{mock_stats['Approval Rate %']}%")
        col3.metric("Avg Risk Score", mock_stats["Avg Risk Score"])
        col4.metric("Avg Processing Time ms", mock_stats["Avg Processing Time ms"])

    # --- Tab 2: Applications ---
    with tab2:
        st.header("Recent Applications")
        search = st.text_input("Search by Decision (APPROVED, REJECTED, UNDER REVIEW)")
        
        # Mock applications list
        mock_apps = [
            {"ID": "1001", "Date": "2026-02-28", "Decision_Raw": "APPROVED", "Score": 0.21, "Processing_Time": 14},
            {"ID": "1002", "Date": "2026-02-28", "Decision_Raw": "REJECTED", "Score": 0.85, "Processing_Time": 15},
            {"ID": "1003", "Date": "2026-02-27", "Decision_Raw": "UNDER REVIEW", "Score": 0.49, "Processing_Time": 21},
            {"ID": "1004", "Date": "2026-02-27", "Decision_Raw": "APPROVED", "Score": 0.35, "Processing_Time": 11}
        ]
        
        df_apps = pd.DataFrame(mock_apps)
        
        # Apply badges
        def get_decision_badge(val):
            if val == "APPROVED": return "✅ APPROVED"
            if val == "REJECTED": return "❌ REJECTED"
            return "⚠️ UNDER REVIEW"
            
        df_apps["Decision"] = df_apps["Decision_Raw"].apply(get_decision_badge)
        
        if search:
            df_apps = df_apps[df_apps["Decision_Raw"].str.contains(search.upper())]
            
        st.dataframe(df_apps[["ID", "Date", "Decision", "Score", "Processing_Time"]])
        
        # Download button
        csv = df_apps.to_csv(index=False).encode('utf-8')
        st.download_button(label="Download CSV", data=csv, file_name='applications.csv', mime='text/csv')

    # --- Tab 3: Fairness Report ---
    with tab3:
        st.header("Fairness Report")
        
        st.info("Team A is generating the fairness report... Showing mock values.")
        
        # Mock fairness output from GET /admin/fairness-report
        fairness_data = {
            "Gender": {"Male": {"TPR": 0.88, "Approval": 0.70}, "Female": {"TPR": 0.85, "Approval": 0.66}},
            "Area": {"Urban": {"TPR": 0.89, "Approval": 0.72}, "Rural": {"TPR": 0.75, "Approval": 0.60}}
        }
        
        for demo_axis, groups in fairness_data.items():
            st.subheader(f"{demo_axis} Disparities")
            
            # Prepare data
            df_fair = pd.DataFrame([
                {"Group": g, "Metric": "TPR", "Value": v["TPR"]} for g,v in groups.items()
            ] + [
                {"Group": g, "Metric": "Approval Rate", "Value": v["Approval"]} for g,v in groups.items()
            ])
            
            # Chart 1 & 2 combined using Plotly
            fig = px.bar(df_fair, x="Metric", y="Value", color="Group", barmode='group', 
                         title=f"{demo_axis} - TPR & Approval Rates")
            st.plotly_chart(fig)
            
            # Calculate gap for disparity flags
            groups_list = list(groups.keys())
            if len(groups_list) >= 2:
                tpr_gap = abs(groups[groups_list[0]]["TPR"] - groups[groups_list[1]]["TPR"])
                app_gap = abs(groups[groups_list[0]]["Approval"] - groups[groups_list[1]]["Approval"])
                
                if tpr_gap > 0.1:
                    st.warning(f"⚠️ High Disparity: True Positive Rate gap between {groups_list[0]} and {groups_list[1]} is {tpr_gap:.2f} (> 0.1)")
                if app_gap > 0.1:
                    st.warning(f"⚠️ High Disparity: Approval Rate gap between {groups_list[0]} and {groups_list[1]} is {app_gap:.2f} (> 0.1)")

    # --- Tab 4: Batch Scoring ---
    with tab4:
        st.header("Batch Scoring")
        uploaded_file = st.file_uploader("Upload CSV file with applicant data", type=["csv"])
        
        if uploaded_file is not None:
            if st.button("Process Batch"):
                # Mock processing bar
                progress_bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.01)
                    progress_bar.progress(i + 1)
                    
                st.success("Batch processing complete!")
                
                # Show mock results
                mock_batch_results = pd.DataFrame({
                    "CustomerID": ["C001", "C002", "C003"],
                    "RiskScore": [0.12, 0.88, 0.45],
                    "Decision": ["APPROVED", "REJECTED", "UNDER REVIEW"]
                })
                st.dataframe(mock_batch_results)
                
                batch_csv = mock_batch_results.to_csv(index=False).encode('utf-8')
                st.download_button(label="Download Predictions", data=batch_csv, file_name='batch_predictions.csv', mime='text/csv')

    # --- Tab 5: System Benchmarks ---
    with tab5:
        st.header("System Performance Benchmarks")
        
        # Mock GET /admin/benchmark-report based on LOCUST output logic from our Python script earlier
        st.subheader("Concurrency Metrics (Requests)")
        df_bench = pd.DataFrame({
            "Concurrent Users": [10, 50, 100],
            "RPS (Requests/sec)": [10.5, 32.4, 45.1],
            "Avg Latency (ms)": [45, 120, 350],
            "P95 Latency (ms)": [80, 250, 800]
        })
        st.table(df_bench)
        
        # Mock Speedup
        st.subheader("Compute Engine Efficiency")
        speedup_ratio = 5.2 
        st.metric("Parallel Execution Speedup (8 Workers vs 1)", f"{speedup_ratio}x", "Target: >4.0x")
