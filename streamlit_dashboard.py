import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.express as px
from prophet import Prophet
import re
import nltk
from pathlib import Path # Required for file checks and persistence

st.set_page_config(page_title=" Financial Tracker + Forecast", layout="wide", initial_sidebar_state="expanded")
if st.session_state.get("logout_triggered"):
    st.session_state.pop("logout_triggered")
    st.rerun()

st.markdown(
    """
    <style>
    /* Main Page Background (Light Purple) */
    .main {
        background-color: #F0E0F7; 
    }
    
    /* Sidebar Background (Slightly Darker Light Purple) */
    .css-1d391kg {
        background-color: #E6CCF2;
    }
    
    /* Input and Select elements background (to make them stand out) */
    .stTextInput>div>div>input, .stTextArea>div>div>textarea, .stSelectbox>div>div {
        background-color: #FFFFFF; /* White */
    }
    
    /* Buttons */
    .stButton>button {
        background-color: #A088B8; /* Medium Purple for Button background */
        color: white; /* White text on buttons */
        border-radius: 8px;
    }
    
    /* Headers (Optional: to make them purple too) */
    h1, h2, h3, .css-1dp5qg, .css-18e3th9 {
        color: #6A0DAD; /* Deep Purple for headers */
    }
    
    </style>
    """,
    unsafe_allow_html=True
)

DATA_FILE = "transactions.csv"

try:
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    nltk.download('punkt')

def get_data_file(username):
    """Returns the unique CSV file path for a given user."""
    data_dir = Path("user_data")
    data_dir.mkdir(exist_ok=True) # Ensure directory exists
    return data_dir / f"transactions_{username}.csv"

def load_transactions():
    """Loads transactions from CSV for the current logged-in user."""
    data_file = get_data_file(CURRENT_USER) 
    if data_file.exists():
        try:
            df = pd.read_csv(data_file)
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date", "Amount", "Category", "Type"])
            
            df = df.drop_duplicates(subset=["Date", "Amount", "Category", "Type"], keep="first")
            
            # Convert Date back to date object for display
            df["Date"] = df["Date"].dt.date
            
            return df
        except Exception as e:
            st.error(f"Error loading user data: {e}")
            return pd.DataFrame(columns=["Date", "Amount", "Category", "Type"])
    else:
        return pd.DataFrame(columns=["Date", "Amount", "Category", "Type"])

def save_transactions(df):
    """Saves the current transactions DataFrame to CSV for the current logged-in user."""
    data_file = get_data_file(CURRENT_USER)
    
    df_clean = df.drop_duplicates(subset=["Date", "Amount", "Category", "Type"], keep="first")
    
    df_clean['Date'] = df_clean['Date'].astype(str)
    df_clean.to_csv(data_file, index=False)
    
    st.session_state.df = load_transactions()
    

# STEP 3: Add this helper function to clean existing data
def clean_existing_data():
    """One-time cleanup to remove duplicates from existing CSV files"""
    if st.session_state.df is not None and not st.session_state.df.empty:
        original_count = len(st.session_state.df)
        
        # Remove duplicates
        df_clean = st.session_state.df.drop_duplicates(
            subset=["Date", "Amount", "Category", "Type"], 
            keep="first"
        )
        
        cleaned_count = len(df_clean)
        
        if original_count > cleaned_count:
            st.session_state.df = df_clean
            save_transactions(df_clean)
            return original_count - cleaned_count
    return 0


# --- GOAL DATA PERSISTENCE FUNCTIONS ---
def get_goals_file(username):
    """Returns the unique CSV file path for user goals."""
    data_dir = Path("user_data")
    data_dir.mkdir(exist_ok=True)
    return data_dir / f"goals_{username}.csv"

def load_goals():
    """Loads goals from CSV for the current user."""
    data_file = get_goals_file(CURRENT_USER)
    if data_file.exists():
        try:
            return pd.read_csv(data_file)
        except Exception:
            return pd.DataFrame(columns=["Type", "Target_Amount", "Target_Date", "Category", "Reduction_Pct", "Created_Date"])
    else:
        return pd.DataFrame(columns=["Type", "Target_Amount", "Target_Date", "Category", "Reduction_Pct", "Created_Date"])

def save_goals(df):
    """Saves the goals DataFrame to CSV."""
    data_file = get_goals_file(CURRENT_USER)
    df.to_csv(data_file, index=False)
    st.session_state.goals_df = load_goals()

def fetch_admin_config(max_retries=5):
    """Fetches the category configuration from the Flask backend."""
    if 'config' in st.session_state:
        return st.session_state.config
        
    for attempt in range(max_retries):
        try:
            # Send the JWT token in the Authorization header
            headers = {'Authorization': f'Bearer {st.session_state.token}'}
            response = requests.get(f"{FLASK_API_URL}/admin/config", headers=headers)
            
            if response.status_code == 200:
                st.session_state.config = response.json()
                return st.session_state.config
            elif response.status_code == 401:
                st.error("Authentication error while fetching config. Please log out and back in.")
                return {"categories": {}}
            else:
                # Log the server error and retry
                st.warning(f"Failed to fetch config (Status: {response.status_code}). Retrying in 1s...")
                time.sleep(1)
        except requests.exceptions.ConnectionError:
            st.error(f"Cannot connect to Flask API at {FLASK_API_URL}. Ensure the server is running.")
            return {"categories": {}}
        except Exception as e:
            st.error(f"An unexpected error occurred while fetching config: {e}")
            return {"categories": {}}

    st.error("Failed to fetch configuration after multiple retries. Using default/empty categories.")
    return {"categories": {}}

def generate_average_forecast(pivot_df, type_name, horizon_months):
    """Generates a stable forecast based on the historical monthly average."""
    
    if pivot_df.empty or type_name not in pivot_df.columns:
        return pd.DataFrame(columns=["Date", "Amount", "Type"])
    
    # Get the last date from historical data
    last_date = pivot_df.index.max()
    
    # Calculate average - use last 3 months if available
    if len(pivot_df) >= 3:
        historical_avg = pivot_df[type_name].tail(3).mean()
    else:
        historical_avg = pivot_df[type_name].mean()
    
    # Ensure valid average
    if pd.isna(historical_avg) or historical_avg < 0:
        historical_avg = 0.0

    # Add one month to last_date to get first forecast month
    first_forecast_month = last_date + pd.DateOffset(months=1)
    first_forecast_month = first_forecast_month.replace(day=1)  # Ensure month start
    
    # Generate the forecast dates
    future_dates = pd.date_range(
        start=first_forecast_month,
        periods=horizon_months,
        freq='MS'
    )
    
    # Create forecast rows
    forecast_rows = []
    for future_date in future_dates:
        forecast_rows.append({
            "Date": future_date,
            "Amount": float(historical_avg),
            "Type": type_name
        })
    
    result_df = pd.DataFrame(forecast_rows)
    result_df["Amount"] = result_df["Amount"].clip(lower=0.0)
    
    return result_df


def parse_transaction_nltk(text):
    text = text.lower().strip()
    today = datetime.today().date()

    # STEP 1: Extract date FIRST (to remove it from consideration)
    date_value = today
    date_pattern = None
    
    if "today" in text:
        date_value = today
    elif "yesterday" in text:
        date_value = today - timedelta(days=1)
    else:
        # Look for YYYY-MM-DD format
        date_match = re.search(r'(\d{4}-\d{2}-\d{2})', text)
        if date_match:
            date_pattern = date_match.group(1)
            date_value = pd.to_datetime(date_pattern).date()
        else:
            # Try MM/DD/YYYY format
            date_match = re.search(r'(\d{2}/\d{2}/\d{4})', text)
            if date_match:
                date_pattern = date_match.group(1)
                date_value = pd.to_datetime(date_pattern).date()
    
    # STEP 2: Extract amount (excluding the date pattern)
    # Remove the date from text before extracting amount
    text_without_date = text
    if date_pattern:
        text_without_date = text.replace(date_pattern, '')
    
    # Now find the amount - match any number (including decimals)
    amt_match = re.search(r'\b(\d+(?:\.\d+)?)\b', text_without_date)
    amount = float(amt_match.group(1)) if amt_match else 0.0
    # STEP 3: Determine Type
    t_type = "Expense"
    if any(word in text for word in ["earned", "received", "income", "salary", "bonus", "deposit", "got paid"]):
        t_type = "Income"

    # STEP 4: Categorize

    config = fetch_admin_config()
    categories = config.get("categories", {})

    if not categories:
     categories = {
        "Food": ["food", "grocer", "restaurant", "snack", "coffee", "takeout", "delivery"],
        "Rent": ["rent", "lease", "housing"],
        "Salary": ["salary", "income", "bonus", "paycheck"],
        "Entertainment": ["movie", "game", "music", "cinema", "netflix", "hulu"],
        "Travel": ["bus", "train", "flight", "cab", "petrol", "fuel"],
        "Utilities": ["bill", "electricity", "water", "internet", "mobile"],
        "Health": ["doctor", "pharmacy", "hospital", "medicine"],
        "Shopping": ["clothes", "amazon", "online shopping", "mall", "shoe", "purchase"],
        "Investment": ["stock", "bond", "sip", "fd"],
        "Home Maintenance": ["repair", "furniture", "appliance", "maintenance", "tool", "decor"],
        "Vehicle": ["car payment", "loan", "emi", "service", "parking", "toll"],
        "Education": ["tuition", "course", "book", "training", "class"],
        "Personal Care": ["salon", "barber", "cosmetic", "makeup", "spa", "gym"],
        "Gifts & Donations": ["gift", "present", "donation", "charity", "birthday"]
    }

    category = "Uncategorized"
    for cat, words in categories.items():
        if any(w in text for w in words):
            category = cat
            break

    return {
        "Date": date_value,
        "Amount": amount,
        "Category": category,
        "Type": t_type
    }

# --- IMPORTS FOR AUTHENTICATION ---
import requests 
import json
import time

# --- AUTHENTICATION FUNCTIONS ---
# --- AUTHENTICATION FUNCTIONS ---
FLASK_API_URL = "http://127.0.0.1:5000"
ADMIN_USER = 'admin' # Must match the user defined in app.py

def is_admin():
    """Checks if the currently logged-in user is the admin."""
    return st.session_state.get('username') == ADMIN_USER
def login_form():
    st.subheader("🔒 Login / Register")
    
    choice = st.radio("Select Option:", ["Login", "Register"], horizontal=True)
    
    # --- Form Definition ---
    with st.form(key='auth_form', clear_on_submit=True):
        username = st.text_input("Username", key="auth_username")
        password = st.text_input("Password", type="password", key="auth_password")
        
        # Define the email field ONLY if 'Register' is selected.
        # This prevents the duplicated ID error and ensures the field is always present in the form definition.
        email = None
        if choice == "Register":
            # The key 'auth_email' is unique and ties the widget state to the current mode
            email = st.text_input("Email (Optional)", key="auth_email")
        
        submitted = st.form_submit_button(choice) 

        if submitted:
            if choice == "Register":
                # --- Registration Logic ---
                # Use the value of the 'email' variable defined just above
                # Note: if email is None (because choice was not Register), this won't run.
                response = requests.post(f"{FLASK_API_URL}/register", json={"username": username, "password": password, "email": email})
                
                if response.status_code == 201:
                    st.success("✅ Registration successful. Please login.")
                else:
                    try:
                        error_msg = response.json().get("msg", f"Registration failed. Status: {response.status_code}")
                        st.error(error_msg)
                    except requests.exceptions.JSONDecodeError:
                        st.error(f"Registration failed. Server returned non-JSON response with status code {response.status_code}.")

            elif choice == "Login":
                # --- Login Logic ---
                response = requests.post(f"{FLASK_API_URL}/login", json={"username": username, "password": password})
                
                if response.status_code == 200:
                    token_data = response.json()
                    st.session_state.token = token_data['access_token']
                    st.session_state.username = token_data['username']
                    st.success(f"Welcome, {token_data['username']}!")
                    st.rerun()
                else:
                    try:
                        error_msg = response.json().get("msg", f"Login failed. Status: {response.status_code}")
                        st.error(error_msg)
                    except requests.exceptions.JSONDecodeError:
                        st.error(f"Login failed. Server returned non-JSON response with status code {response.status_code}.")

# The rest of the app logic remains the same (no other changes needed outside this function)
        
        # NOTE: No other elif/else is needed here.
                            
# --- Main App Logic Check ---
if "username" not in st.session_state or "token" not in st.session_state:
    login_form()
    st.stop() # Stop rendering the rest of the app if not logged in

# Logged-in user variables
CURRENT_USER = st.session_state.username

# def logout():
#     st.session_state.pop('username', None)
#     st.session_state.pop('token', None)
#     st.rerun()

def logout():
    keys_to_clear = [
        "username", 
        "token", 
        "df", 
        "forecast_df", 
        "goals_df", 
        "config"
    ]
    
    for key in keys_to_clear:
        st.session_state.pop(key, None)
    
    st.session_state['logout_triggered'] = True
    st.rerun()


# Display Logout button in the sidebar once logged in
st.sidebar.button("Logout", on_click=logout)

# --- STREAMLIT PAGE SETUP ---
# st.set_page_config(page_title="💰 Financial Tracker + Forecast", layout="wide")
st.title(" Financial Tracker + Forecast (NLTK Version)")

# Initialize session state with data loaded from CSV (FIX)
if "df" not in st.session_state:
    st.session_state.df = load_transactions()
if "forecast_df" not in st.session_state:
    st.session_state.forecast_df = pd.DataFrame(columns=["Date", "Amount", "Category", "Type"])

if "goals_df" not in st.session_state:
    st.session_state.goals_df = load_goals()

st.sidebar.header("Input Options")
input_option = st.sidebar.radio("Choose input method:", ["Manual Entry (NLTK)", "Upload CSV"])


if input_option == "Manual Entry (NLTK)":
    st.subheader("🧠 Smart Transaction Entry (NLTK-based)")
    with st.form("nl_entry_form"):
        user_input = st.text_area("Describe your transaction (e.g., 'Yesterday I spent 500 on groceries')", height=100)
        
        # Add the common examples back so users know how to enter multiple
        st.caption("Examples: \"I have spent 500 on movies\", \"Spent 1000 for cab\", \"Earned 5000 salary\" (one transaction per line)")
        
        submitted = st.form_submit_button("Add Entry")

        if submitted and user_input.strip():
            # --- ✅ FIX: Split input into individual transactions ---
            # Split the input by newline, filtering out any blank lines
            transactions = [line.strip() for line in user_input.split('\n') if line.strip()]
            
            new_entries = []
            
            for transaction_text in transactions:
                # Process each transaction line separately
                result = parse_transaction_nltk(transaction_text)
                new_entries.append(result)
                
            if new_entries:
        # Combine ALL new entries into a single DataFrame update
                new_entry_df = pd.DataFrame(new_entries)
        
        # Update session state
                st.session_state.df = pd.concat([st.session_state.df, new_entry_df], ignore_index=True)
        
        # Save the updated DataFrame
                save_transactions(st.session_state.df) 
        
        # VERIFICATION - Check what was actually saved
                st.success(f"✅ Successfully added **{len(new_entries)}** entries.")
                st.json(new_entries)
                st.write("### Verification After Save:")
                st.write(f"**Total transactions in database:** {len(st.session_state.df)}")
                income_check = st.session_state.df[st.session_state.df['Type']=='Income']['Amount'].sum()
                expense_check = st.session_state.df[st.session_state.df['Type']=='Expense']['Amount'].sum()
                st.write(f"**Total Income:** ₹{income_check:,.2f}")
                st.write(f"**Total Expense:** ₹{expense_check:,.2f}")
            else:
               st.warning("No valid transactions were entered.")


if input_option == "Upload CSV":
    st.subheader("📤 Upload CSV")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)
            
            # --- REQUIRED COLUMNS FIX (Must match what the app uses: Date, Amount, Category, Type) ---
            # NOTE: Your CSV generator creates different columns. You need to map or use the correct ones.
            # Assuming you will modify your CSV generator to output these minimal required columns.
            required_cols = {"Date", "Amount", "Category", "Type"} 
            
            if not required_cols.issubset(df_upload.columns):
                # The error message in the image was slightly different, so I'm using the minimal set here.
                st.error(f"CSV must include columns: {required_cols}. Your CSV has: {list(df_upload.columns)}")
            else:
                df_upload = df_upload[list(required_cols)] # Filter to only the required columns
                df_upload["Date"] = pd.to_datetime(df_upload["Date"], errors="coerce").dt.date # Convert to date object
                
                st.session_state.df = pd.concat([st.session_state.df, df_upload], ignore_index=True)
                
                # Save the merged DataFrame (FIX)
                save_transactions(st.session_state.df)
                
                st.success("✅ File uploaded successfully!")
        except Exception as e:
            st.error(f"Error reading CSV: {e}")
st.sidebar.divider()
st.sidebar.subheader("🎯 Set Financial Goal")

with st.sidebar.form("goal_form_sidebar"):
    goal_type = st.selectbox("Goal Type", ["Savings Target", "Spending Reduction"])
    
    if goal_type == "Savings Target":
        st.caption("Example: Save ₹50,000 by Dec 31st")
        target_amount = st.number_input("Target Amount (₹)", min_value=1.0)
        target_date = st.date_input("Target Date", min_value=datetime.today())
        category = "All"
        reduction_pct = 0.0
        
    else: # Spending Reduction
        st.caption("Example: Reduce 'Food' spending by 10% vs last month")
        # Get unique categories from existing data
        if not st.session_state.df.empty:
            avail_cats = st.session_state.df["Category"].unique().tolist()
        else:
            avail_cats = ["Food", "Travel", "Rent"]
        
        category = st.selectbox("Category", avail_cats)
        reduction_pct = st.slider("Reduction %", 1, 100, 10)
        target_amount = 0.0 # Calculated dynamically later
        target_date = datetime.today().date()

    submitted_goal = st.form_submit_button("Set Goal")
    
    if submitted_goal:
        new_goal = {
            "Type": goal_type,
            "Target_Amount": target_amount,
            "Target_Date": target_date,
            "Category": category,
            "Reduction_Pct": reduction_pct,
            "Created_Date": datetime.today().date()
        }
        new_goal_df = pd.DataFrame([new_goal])
        st.session_state.goals_df = pd.concat([st.session_state.goals_df, new_goal_df], ignore_index=True)
        save_goals(st.session_state.goals_df)
        st.success("Goal Added!")
def render_admin_dashboard():
    """Renders the Admin Dashboard content."""
    st.title("🛡️ Admin Dashboard")

    st.subheader("System Usage Monitoring")
    if st.button("Refresh Usage Data"):
        # Explicitly fetch usage data
        pass # The usage data fetch is done inside the block below

    try:
        headers = {'Authorization': f'Bearer {st.session_state.token}'}
        usage_response = requests.get(f"{FLASK_API_URL}/admin/usage", headers=headers)
        
        if usage_response.status_code == 200:
            usage_data = usage_response.json()
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Active Users", usage_data.get("total_active_users"))
            col2.metric("Total Transactions", usage_data.get("total_transactions"))
            col3.metric("Flask Status", "Operational (200)")
            
            st.markdown("---")
            st.caption("Detailed User Data File Status:")
            st.dataframe(pd.DataFrame(usage_data.get("detailed_usage", [])))

        else:
            st.error(f"Failed to fetch usage data (Status: {usage_response.status_code}): {usage_response.json().get('msg')}")

    except requests.exceptions.ConnectionError:
        st.error(f"Cannot connect to Flask API at {FLASK_API_URL} for usage data.")

    st.subheader("Category Management")
    current_config = fetch_admin_config()
    current_categories = current_config.get("categories", {})

    st.caption("Edit the JSON structure below to update transaction categorization rules.")
    
    # Pre-populate text area with current JSON config
    config_json_str = st.text_area(
        "JSON Configuration", 
        json.dumps(current_categories, indent=4), 
        height=400,
        key="admin_config_json"
    )

    if st.button("💾 Save New Categories"):
        try:
            new_categories = json.loads(config_json_str)
            
            # Send the new configuration to the Flask backend
            headers = {'Authorization': f'Bearer {st.session_state.token}'}
            response = requests.post(f"{FLASK_API_URL}/admin/config", 
                                     headers=headers, 
                                     json={"categories": new_categories})
            
            if response.status_code == 200:
                st.success("✅ Categories updated successfully in Flask backend and live app!")
                # Update session state immediately
                st.session_state.config = response.json().get('config', current_config) 
                st.rerun()
            else:
                st.error(f"Failed to save configuration (Status: {response.status_code}): {response.json().get('msg')}")
                
        except json.JSONDecodeError:
            st.error("Invalid JSON format. Please check the syntax.")
        except requests.exceptions.ConnectionError:
            st.error(f"Cannot connect to Flask API at {FLASK_API_URL}.")

# tab1, tab2, tab3 = st.tabs(["📊 Data Overview", "🔮 Forecasting", "🎯 Goal Setting"])

tab_list = ["📊 Data Overview", "🔮 Forecasting", "🎯 Goal Setting"]
if is_admin():
    tab_list.append("🛡️ Admin Dashboard")
    
tab_objects = st.tabs(tab_list)
tab1, tab2, tab3 = tab_objects[:3]
admin_tab = tab_objects[3] if is_admin() else None # Get the admin tab object if it exists

# NEW: Add the Admin Tab logic at the end
if admin_tab is not None:
    with admin_tab:
        render_admin_dashboard()

# Add a cleanup button in the sidebar
if not st.session_state.df.empty:
    st.sidebar.divider()
    st.sidebar.subheader("🧹 Data Management")
    
    total_transactions = len(st.session_state.df)
    st.sidebar.metric("Total Transactions", total_transactions)
    
    if st.sidebar.button("🗑️ Remove Duplicates"):
        removed = clean_existing_data()
        if removed > 0:
            st.sidebar.success(f"✅ Removed {removed:,} duplicate entries!")
            st.rerun()
        else:
            st.sidebar.info("No duplicates found!")
    
    # if st.sidebar.button("⚠️ Clear All Data", type="secondary"):
    #     if st.sidebar.checkbox("Are you sure? This cannot be undone!"):
    #         st.session_state.df = pd.DataFrame(columns=["Date", "Amount", "Category", "Type"])
    #         save_transactions(st.session_state.df)
    #         st.sidebar.success("All data cleared!")
    #         st.rerun()

    confirm_clear = st.sidebar.checkbox("Are you sure? This cannot be undone!")
    if st.sidebar.button("⚠️ Clear All Data", type="secondary"):
         if confirm_clear:
             st.session_state.df = pd.DataFrame(columns=["Date", "Amount", "Category", "Type"])
             save_transactions(st.session_state.df)
             st.sidebar.success("All data cleared!")
             st.rerun()
         else:
             st.sidebar.warning("Please confirm before clearing!")
             

with tab1:
    # ... (content remains the same)
    if st.session_state.df.empty:
        st.info("Please add or upload transaction data to begin.")
    else:
        df = st.session_state.df.copy()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        st.subheader("Transaction Data")
        st.dataframe(df.sort_values("Date", ascending=False), use_container_width=True)
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download CSV", data=csv, file_name="financial_data.csv", mime="text/csv")

        st.subheader("📈 Expense & Income Overview")
        view = st.radio("View by:", ["Monthly", "Yearly"], horizontal=True)

        if view == "Monthly":
            years = sorted(df["Date"].dt.year.unique())
            year = st.selectbox("Select Year", years, key="year_m")
            month = st.selectbox("Select Month", range(1, 13), format_func=lambda x: datetime(1900, x, 1).strftime('%B'), key="month_m")
            filtered = df[(df["Date"].dt.year == year) & (df["Date"].dt.month == month)]
            title = f"{datetime(1900, month, 1).strftime('%B')} {year}"
        else:
            years = sorted(df["Date"].dt.year.unique())
            year = st.selectbox("Select Year", years, key="year_y")
            filtered = df[df["Date"].dt.year == year]
            title = f"{year}"

        exp = filtered[filtered["Type"].str.lower() == "expense"]
        if not exp.empty:
            cat_sum = exp.groupby("Category")["Amount"].sum().reset_index()
            fig = px.pie(cat_sum, names="Category", values="Amount", title=f"Expenses by Category ({title})", hole=0.4)
            st.plotly_chart(fig, use_container_width=True)

        if not filtered.empty:
            filtered["Month"] = filtered["Date"].dt.month
            monthly_sum = filtered.groupby(["Month", "Type"])["Amount"].sum().reset_index()
            monthly_sum["Month"] = monthly_sum["Month"].apply(lambda x: datetime(1900, x, 1).strftime('%b'))
            fig_bar = px.bar(monthly_sum, x="Month", y="Amount", color="Type",
                             title=f"Income vs Expense ({title})", barmode="group",
                             color_discrete_map={'Income': '#00B873', 'Expense': '#FF4B4B'}, template="plotly_dark")
            st.plotly_chart(fig_bar, use_container_width=True)



with tab2:
    if st.session_state.df.empty:
        st.info("Add or upload data before forecasting.")
    else:
        st.subheader("🔮 Forecast Options")
        horizon = st.radio("Forecast Duration:", ["Next 1 Month", "Next 6 Months", "Next 12 Months"], 
                          horizontal=True, key="horizon_radio_2")
        horizon_months = {"Next 1 Month": 1, "Next 6 Months": 6, "Next 12 Months": 12}[horizon]

        if st.button("Run Forecast"):
            df_hist = st.session_state.df.copy()
            df_hist["Date"] = pd.to_datetime(df_hist["Date"], errors="coerce")
            df_hist = df_hist.dropna(subset=["Date"])
            
            # DEBUG: Show raw data
            with st.expander("🔍 Debug: Raw Historical Data"):
                st.write("**Transactions:**", len(df_hist))
                st.write("**Date Range:**", df_hist["Date"].min(), "to", df_hist["Date"].max())
                income_total = df_hist[df_hist["Type"]=="Income"]["Amount"].sum()
                expense_total = df_hist[df_hist["Type"]=="Expense"]["Amount"].sum()
                st.write(f"**Total Income:** ₹{income_total:,.2f}")
                st.write(f"**Total Expense:** ₹{expense_total:,.2f}")
            
            # Create proper monthly aggregation
            df_hist["YearMonth"] = df_hist["Date"].dt.to_period("M")
            monthly = df_hist.groupby(["YearMonth", "Type"])["Amount"].sum().reset_index()
            monthly["Date"] = monthly["YearMonth"].dt.to_timestamp()
            
            # DEBUG: Show monthly aggregation
            with st.expander("🔍 Debug: Monthly Aggregation"):
                st.dataframe(monthly)
            
            # Create pivot table
            pivot = monthly.pivot(index="Date", columns="Type", values="Amount").fillna(0.0)
            
            # DEBUG: Show pivot
            with st.expander("🔍 Debug: Pivot Table"):
                st.dataframe(pivot)
                
                st.write(f"**Average Income/Month:** ₹{pivot['Income'].mean():,.2f}")
                st.write(f"**Average Expense/Month:** ₹{pivot['Expense'].mean():,.2f}")
            
            # Ensure both Income and Expense columns exist
            for t in ["Income", "Expense"]:
                if t not in pivot.columns:
                    pivot[t] = 0.0

            # Check if we have enough data
            unique_months = len(pivot)
            st.info(f"📊 Found {unique_months} months of historical data")
            
            
            # if unique_months > 2000:
            #     st.error("⚠️ Very large dataset. Forecast may be slow.")
            #     st.stop()

    
            if unique_months == 0:
                st.error("⚠️ No valid transaction data found. Please add transactions first.")
                st.stop()
            
            PROPHET_THRESHOLD = 3  # Minimum 3 months for reasonable forecast
            USE_PROPHET = unique_months >= PROPHET_THRESHOLD

            forecasts = []
            
            if USE_PROPHET:
                with st.spinner('🔮 Running Prophet Forecast...'):
                    for t in ["Income", "Expense"]:
                        data = pivot[[t]].reset_index()
                        data.columns = ["ds", "y"]

                        if data["y"].sum() == 0:
                            continue

                        try:
                            model = Prophet(
                                yearly_seasonality=False,
                                weekly_seasonality=False,
                                daily_seasonality=False,
                                changepoint_prior_scale=0.05,
                                seasonality_prior_scale=10.0,
                                interval_width=0.95
                            )
                            
                            model.fit(data)
                            future = model.make_future_dataframe(periods=horizon_months, freq="MS")
                            pred = model.predict(future)

                            f = pred[["ds", "yhat"]].tail(horizon_months).copy()
                            f["Type"] = t
                            f.rename(columns={"ds": "Date", "yhat": "Amount"}, inplace=True)
                            f["Amount"] = f["Amount"].clip(lower=0.0)
                            
                            st.write(f"✅ Prophet forecast for {t}: Avg ₹{f['Amount'].mean():,.2f}/month")
                            forecasts.append(f)
                        except Exception as e:
                            st.warning(f"Prophet failed for {t}, using average method.")
                            f = generate_average_forecast(pivot, t, horizon_months)
                            if not f.empty:
                                st.write(f"✅ Average forecast for {t}: Avg ₹{f['Amount'].mean():,.2f}/month")
                                forecasts.append(f)
            else:
                st.warning(f"⚠️ Only {unique_months} months of data. Using average-based forecast (3+ months recommended for better accuracy).")
                for t in ["Income", "Expense"]:
                    if t in pivot.columns and pivot[t].sum() > 0:
                        f = generate_average_forecast(pivot, t, horizon_months)
                        if not f.empty:
                            st.write(f"✅ Average forecast for {t}: Avg ₹{f['Amount'].mean():,.2f}/month")
                            forecasts.append(f)

            if not forecasts:
                st.error("❌ Unable to generate forecast. Please check your data.")
                st.stop()
            
            # Combine forecasts
            f_all = pd.concat(forecasts, ignore_index=True)
            f_all["Amount"] = f_all["Amount"].clip(lower=0.0)

            # Calculate category distribution PERCENTAGE
            cat_shares = {}
            for t in ["Income", "Expense"]:
                hist = df_hist[df_hist["Type"] == t]
                if hist.empty:
                    cat_shares[t] = {"Uncategorized": 1.0}
                else:
                    last_date = hist["Date"].max()
                    three_months_ago = last_date - pd.DateOffset(months=3)
                    recent = hist[hist["Date"] >= three_months_ago]
                    
                    if recent.empty:
                        recent = hist
                    
                    s = recent.groupby("Category")["Amount"].sum()
                    total = s.sum()
                    
                    if total > 0:
                        cat_shares[t] = (s / total).to_dict()
                    else:
                        cat_shares[t] = {"Uncategorized": 1.0}

            # Create detailed forecast with categories
            rows = []
            for _, row_data in f_all.iterrows():
                forecast_date = row_data["Date"]
                forecast_total = row_data["Amount"]
                forecast_type = row_data["Type"]
                
                shares = cat_shares.get(forecast_type, {"Uncategorized": 1.0})
                
                for cat, percentage in shares.items():
                    cat_amount = forecast_total * percentage
                    if cat_amount > 0:
                        rows.append({
                            "Date": forecast_date,
                            "Amount": round(cat_amount, 2),
                            "Category": cat,
                            "Type": forecast_type
                        })

            forecast_df = pd.DataFrame(rows)
            st.session_state.forecast_df = forecast_df
            st.success("✅ Forecast complete!")
            
            # Display results
            st.subheader("📋 Forecast Details")
            st.dataframe(forecast_df.head(50), use_container_width=True)
            
            csv = forecast_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Forecast CSV", data=csv, 
                             file_name="forecast.csv", mime="text/csv")

            # Calculate summary metrics
            inc_forecast = forecast_df[forecast_df["Type"] == "Income"].groupby("Date")["Amount"].sum()
            exp_forecast = forecast_df[forecast_df["Type"] == "Expense"].groupby("Date")["Amount"].sum()
            
            total_income = inc_forecast.sum()
            total_expense = exp_forecast.sum()
            total_savings = total_income - total_expense

            st.subheader("💡 Projected Financial Summary")
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Forecasted Income", f"₹{total_income:,.2f}")
            col2.metric("Total Forecasted Expense", f"₹{total_expense:,.2f}")
            col3.metric("Projected Savings", f"₹{total_savings:,.2f}", 
                      delta=f"{(total_savings/total_income*100):.1f}% savings rate" if total_income > 0 else "N/A")

            # Visualizations
            import matplotlib.pyplot as plt
            import seaborn as sns

            # Historical vs Forecast comparison
            exp_hist = df_hist[df_hist["Type"] == "Expense"].groupby(
                df_hist["Date"].dt.to_period("M").dt.to_timestamp()
            )["Amount"].sum().reset_index()
            
            exp_forecast_agg = forecast_df[forecast_df["Type"] == "Expense"].groupby("Date")["Amount"].sum().reset_index()

            if not exp_forecast_agg.empty:
                st.subheader("📉 Historical vs Forecasted Expenses")
                fig, ax = plt.subplots(figsize=(12, 5))
                
                ax.plot(exp_hist["Date"], exp_hist["Amount"], 
                       marker='o', linewidth=2, label="Actual Expenses", color='#1f77b4')
                ax.plot(exp_forecast_agg["Date"], exp_forecast_agg["Amount"], 
                       marker='s', linewidth=2, linestyle="--", label="Forecasted Expenses", color='#ff7f0e')
                
                ax.set_title(f"Expense Trend: Actual vs Forecast ({horizon})", fontsize=14, fontweight='bold')
                ax.set_xlabel("Date", fontsize=12)
                ax.set_ylabel("Amount (₹)", fontsize=12)
                ax.legend(fontsize=10)
                ax.grid(True, alpha=0.3)
                plt.xticks(rotation=45)
                plt.tight_layout()
                st.pyplot(fig)

            # Category breakdown
            exp_forecast_full = forecast_df[forecast_df["Type"] == "Expense"]
            if not exp_forecast_full.empty:
                cat_sum = exp_forecast_full.groupby("Category")["Amount"].sum().reset_index()
                fig = px.pie(cat_sum, names="Category", values="Amount",
                           title=f"Forecasted Expenses by Category ({horizon})", 
                           hole=0.4, color_discrete_sequence=px.colors.qualitative.Set3)
                st.plotly_chart(fig, use_container_width=True)

            # Monthly breakdown
            forecast_df_copy = forecast_df.copy()
            forecast_df_copy["Month"] = pd.to_datetime(forecast_df_copy["Date"]).dt.strftime('%b %Y')
            monthly_sum = forecast_df_copy.groupby(["Month", "Type"])["Amount"].sum().reset_index()
            
            fig_bar = px.bar(monthly_sum, x="Month", y="Amount", color="Type",
                           title=f"Forecasted Monthly Breakdown ({horizon})", 
                           barmode="group",
                           color_discrete_map={'Income': '#00B873', 'Expense': '#FF4B4B'},
                           text_auto='.2s')
            fig_bar.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig_bar, use_container_width=True)

with tab3:
    st.subheader("📊 Your Financial Goals Progress")
    
    if st.session_state.goals_df.empty:
        st.info("No goals set yet. Use the sidebar to add one!") # Updated message
    else:
        for index, row in st.session_state.goals_df.iterrows():
            st.markdown(f"### {row['Type']} - {row['Category'] if row['Type'] == 'Spending Reduction' else ''}")
            
            # ... (Keep the rest of your progress tracking logic: Savings Target & Spending Reduction logic) ...
            # ... (Copy logic from line ~625 to end of file from your previous code) ...
            
            # --- LOGIC FOR SAVINGS TARGET ---
            if row['Type'] == "Savings Target":
                 # ... (same as before) ...
                 curr_income = st.session_state.df[st.session_state.df["Type"] == "Income"]["Amount"].sum()
                 curr_expense = st.session_state.df[st.session_state.df["Type"] == "Expense"]["Amount"].sum()
                 current_savings = curr_income - curr_expense
                 
                 target = float(row['Target_Amount'])
                 progress = min(max(current_savings / target, 0.0), 1.0) if target > 0 else 0.0
                 
                 col1, col2 = st.columns([3, 1])
                 with col1:
                     st.progress(progress)
                     st.caption(f"Target Date: {row['Target_Date']}")
                 with col2:
                     st.metric("Progress", f"{progress*100:.1f}%", f"₹{current_savings:,.0f} / ₹{target:,.0f}")

            # --- LOGIC FOR SPENDING REDUCTION ---
            elif row['Type'] == "Spending Reduction":
                 # ... (same as before) ...
                 today = datetime.today()
                 first_day_this_month = today.replace(day=1)
                 last_month_end = first_day_this_month - timedelta(days=1)
                 last_month_start = last_month_end.replace(day=1)
                 
                 df = st.session_state.df.copy()
                 df["Date"] = pd.to_datetime(df["Date"])
                 
                 mask_last = (df["Date"] >= pd.Timestamp(last_month_start)) & (df["Date"] <= pd.Timestamp(last_month_end)) & (df["Category"] == row['Category'])
                 baseline_spend = df.loc[mask_last, "Amount"].sum()
                 
                 if baseline_spend == 0:
                     st.warning(f"No spending history found for '{row['Category']}' last month to compare.")
                     target_cap = 0 
                 else:
                     target_cap = baseline_spend * (1 - (row['Reduction_Pct'] / 100))
                 
                 mask_this = (df["Date"] >= pd.Timestamp(first_day_this_month)) & (df["Category"] == row['Category'])
                 current_spend = df.loc[mask_this, "Amount"].sum()
                 
                 delta_val = target_cap - current_spend 
                 color = "normal" if delta_val >= 0 else "inverse"
                 
                 st.write(f"📉 Goal: Reduce **{row['Category']}** spending by {row['Reduction_Pct']}%")
                 if baseline_spend > 0:
                     st.write(f"Base (Last Month): ₹{baseline_spend:,.2f} | **Cap Limit: ₹{target_cap:,.2f}**")
                     
                     col1, col2 = st.columns(2)
                     col1.metric("Current Spent (This Month)", f"₹{current_spend:,.2f}", delta=f"{delta_val:,.2f} left", delta_color=color)
                     
                     if current_spend > target_cap:
                         st.error(f"⚠️ You have exceeded your reduction goal by ₹{current_spend - target_cap:,.2f}!")
                     else:
                         st.success(f"✅ You are on track! Under limit by ₹{target_cap - current_spend:,.2f}")

            if st.button(f"Delete Goal", key=f"del_{index}"):
                st.session_state.goals_df = st.session_state.goals_df.drop(index).reset_index(drop=True)
                save_goals(st.session_state.goals_df)
                st.rerun()
            
            st.divider()