import os
import requests
import streamlit as st

# Configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Setup session state for authentication
if "token" not in st.session_state:
    st.session_state["token"] = None
if "user_email" not in st.session_state:
    st.session_state["user_email"] = None
if "user_role" not in st.session_state:
    st.session_state["user_role"] = None
if "predictions" not in st.session_state:
    st.session_state["predictions"] = []

st.set_page_config(page_title="FinAccess Platform", page_icon="🏦", layout="wide")

# Sidebar Authentication Flow
with st.sidebar:
    st.title("🏦 FinAccess")
    st.markdown("---")
    
    if st.session_state["token"] is None:
        st.subheader("Login")
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login")
            
            if submitted:
                try:
                    # Correct form-data for OAuth2PasswordRequestForm
                    response = requests.post(
                        f"{API_URL}/auth/login",
                        data={"username": email, "password": password}
                    )
                    
                    if response.status_code == 200:
                        data = response.json()
                        st.session_state["token"] = data["access_token"]
                        
                        # Fetch user info
                        me_response = requests.get(
                            f"{API_URL}/auth/me",
                            headers={"Authorization": f"Bearer {data['access_token']}"}
                        )
                        if me_response.status_code == 200:
                            me_data = me_response.json()
                            st.session_state["user_email"] = me_data["email"]
                            st.session_state["user_role"] = me_data["role"]
                            st.success("Logged in successfully!")
                            st.rerun()
                        else:
                            st.error("Failed to fetch user role.")
                    else:
                        st.error("Invalid email or password")
                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to API server. Is it running?")
        
        st.markdown("[Register for an account](/register)") # Placeholder, assuming register isn't a complex page for this task
    
    else:
        st.success(f"Logged in as: {st.session_state['user_email']}")
        st.info(f"Role: {st.session_state['user_role'].capitalize()}")
        
        if st.button("Logout"):
            st.session_state["token"] = None
            st.session_state["user_email"] = None
            st.session_state["user_role"] = None
            st.session_state["predictions"] = []
            st.rerun()

# Map views based on user role
nav_options = {
    "🏠 Home": "home",
    "ℹ️ About": "about"
}

# Add role specific pages if logged in
if st.session_state["token"]:
    nav_options["📋 Apply for Loan"] = "applicant"
    nav_options["📊 My Results"] = "my_results"
    
    if st.session_state["user_role"] == "admin":
        nav_options["🔧 Admin Panel"] = "admin"

selection = st.sidebar.radio("Navigation", list(nav_options.keys()))

# Main Page Routing
if nav_options[selection] == "home":
    st.title("Welcome to FinAccess Platform")
    st.markdown("Your gateway to fair and predictive loan assessments.")
    
    # System Status Check
    st.subheader("System Status")
    try:
        health = requests.get(f"{API_URL}/health")
        if health.status_code == 200:
            st.success("API Server: ONLINE")
            st.json(health.json())
        else:
            st.error(f"API Server: OFFLINE (Status {health.status_code})")
    except :
        st.error("API Server: UNREACHABLE")

elif nav_options[selection] == "about":
    st.title("About FinAccess")
    st.write("This platform is designed for loan risk assessment.")

elif nav_options[selection] == "applicant":
    # Streamlit multipage app feature handles importing pages
    # But since we use radio buttons for navigation, we load the page files manually
    import pages.applicant as applicant_page
    applicant_page.show_apply_page(API_URL)

elif nav_options[selection] == "my_results":
    import pages.applicant as applicant_page
    applicant_page.show_results_page(API_URL)

elif nav_options[selection] == "admin":
    import pages.admin as admin_page
    admin_page.show_admin_page(API_URL)
