# app.py - Flask Backend for Authentication and Data API
from flask import Flask, request, jsonify, redirect
from flask_jwt_extended import create_access_token, jwt_required, JWTManager, get_jwt_identity
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import timedelta
import os
import json 
from pathlib import Path 
import pandas as pd

# --- Configuration ---
app = Flask(__name__)

# Database configuration (using SQLite for simplicity)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///budgetwise.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# JWT Configuration
app.config["JWT_SECRET_KEY"] = "super-secret-budget-key"  # Change this in production!
app.config["JWT_ACCESS_TOKEN_EXPIRES"] = timedelta(hours=1) 

db = SQLAlchemy(app)
jwt = JWTManager(app)
CORS(app) # Allows Streamlit (different port) to talk to Flask

# NEW: ADMIN CONFIGURATION & PERSISTENCE
# ----------------------------------------------------------------------
CONFIG_FILE = "admin_config.json"
ADMIN_USER = 'admin' # Define the username that has admin access

def load_default_config():
    """Default predefined categories and rules (based on your existing NLTK function)."""
    # This dictionary is what was hardcoded in your streamlit_dashboard.py NLTK parser
    return {
        "categories": {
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
    }

def load_config():
    """Load admin configuration (categories and rules) from a JSON file."""
    if Path(CONFIG_FILE).exists():
        with open(CONFIG_FILE, 'r') as f:
            try:
                # Ensure the file is not empty before loading
                content = f.read()
                if content:
                    return json.loads(content)
                else:
                    return load_default_config()
            except json.JSONDecodeError:
                print("Warning: admin_config.json is invalid. Returning default.")
                return load_default_config()
    return load_default_config()

def save_config(config_data):
    """Save admin configuration to a JSON file."""
    with open(CONFIG_FILE, 'w') as f:
        json.dump(config_data, f, indent=4)

def is_admin_user(username):
    """Checks if the authenticated user is the designated admin."""
    return username.lower() == ADMIN_USER

# Initialize/Load config at startup
app.config['ADMIN_CONFIG'] = load_config()


# --- Database Model ---
class User(db.Model):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    # Profile Management: Add basic fields here
    email = db.Column(db.String(120), unique=True, nullable=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

# --- Initialization ---
with app.app_context():
    db.create_all()

# --- User Registration Route ---
@app.route('/register', methods=['POST'])
def register():
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')
    
    email = data.get('email')
    if email == "":
        email = None

    if not username or not password:
        return jsonify({"msg": "Missing username or password"}), 400

    if User.query.filter_by(username=username).first():
        return jsonify({"msg": "Username already exists"}), 409

    new_user = User(username=username, email=email)
    new_user.set_password(password)
    
    db.session.add(new_user)
    db.session.commit()
    return jsonify({"msg": "User created successfully", "username": username}), 201

# --- Login System Route (JWT Generation) ---
@app.route('/login', methods=['POST'])
def login():
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')

    user = User.query.filter_by(username=username).first()

    if user is None or not user.check_password(password):
        return jsonify({"msg": "Bad username or password"}), 401
    
    # Create the access token using the user's username (identity)
    access_token = create_access_token(identity=user.username)
    return jsonify(access_token=access_token, username=user.username), 200

# --- Profile Management Route (Protected by JWT) ---
@app.route('/profile', methods=['GET', 'PUT'])
@jwt_required()
def profile():
    current_user_username = get_jwt_identity()
    user = User.query.filter_by(username=current_user_username).first()

    if request.method == 'GET':
        return jsonify({
            "username": user.username,
            "email": user.email,
            "id": user.id
        }), 200
    
    # PUT: Update Profile
    data = request.get_json()
    if 'email' in data:
        user.email = data['email']
    
    # Optional: Allow password change
    if 'new_password' in data and data['new_password']:
        user.set_password(data['new_password'])
    
    db.session.commit()
    return jsonify({"msg": "Profile updated successfully", "username": user.username}), 200

# NEW: ADMIN ENDPOINTS
# ----------------------------------------------------------------------

@app.route('/admin/config', methods=['GET'])
@jwt_required()
def get_config():
    """Returns the current category and rule configuration."""
    current_user = get_jwt_identity()
    # No admin check here, as regular users need this config for NLTK parsing
    # The config just gets the predefined rules
    return jsonify(app.config['ADMIN_CONFIG']), 200

@app.route('/admin/config', methods=['POST'])
@jwt_required()
def update_config():
    """Allows Admin to update the category and rule configuration."""
    current_user = get_jwt_identity()
    if not is_admin_user(current_user):
        return jsonify({"msg": "Admin privileges required"}), 403
    
    data = request.get_json()
    if 'categories' not in data:
        return jsonify({"msg": "Missing 'categories' in request body"}), 400

    # Update config and save
    app.config['ADMIN_CONFIG']['categories'] = data['categories']
    save_config(app.config['ADMIN_CONFIG'])

    return jsonify({"msg": "Configuration updated successfully", "config": app.config['ADMIN_CONFIG']}), 200

@app.route('/admin/usage', methods=['GET'])
@jwt_required()
def get_usage():
    """Returns system usage statistics for monitoring (Admin only)."""
    current_user = get_jwt_identity()
    if not is_admin_user(current_user):
        return jsonify({"msg": "Admin privileges required"}), 403

    # Scan user_data directory for files to monitor system usage
    user_data_dir = Path("user_data")
    if not user_data_dir.exists():
        return jsonify({"total_active_users": 0, "total_transactions": 0, "detailed_usage": []}), 200

    usage_data = []
    user_files = list(user_data_dir.glob("transactions_*.csv"))
    
    # Get unique usernames from the file names
    unique_usernames = set(f.stem.split('_', 1)[1] for f in user_files)
    total_users = len(unique_usernames)

    total_transactions = 0
    
    # Check consistency of transaction files
    for file_path in user_files:
        username = file_path.stem.split('_', 1)[1]
        try:
            # Read the CSV using pandas
            df = pd.read_csv(file_path)
            record_count = len(df)
            total_transactions += record_count
            usage_data.append({
                "username": username,
                "transaction_count": record_count,
                "file_size_bytes": file_path.stat().st_size
            })
        except Exception as e:
            usage_data.append({
                "username": username,
                "transaction_count": "ERROR",
                "file_size_bytes": "ERROR",
                "error": str(e)
            })

    summary = {
        "total_active_users": total_users,
        "total_transactions": total_transactions,
        "detailed_usage": usage_data
    }
    
    return jsonify(summary), 200

# --- Streamlit Redirect for UI (Optional, but helpful) ---
@app.route('/')
def home():
    # Redirect users to the Streamlit UI which will handle the frontend login form
    return redirect("http://localhost:8501", code=302)


if __name__ == '__main__':
    print("Flask running on http://127.0.0.1:5000")
    print("Streamlit should be running on http://127.0.0.1:8501")
    # You must run Streamlit separately
    app.run(debug=True, port=5000)