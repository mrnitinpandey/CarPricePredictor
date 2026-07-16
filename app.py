import os
import traceback
from difflib import get_close_matches
import numpy as np
import pandas as pd
import joblib
import json
import plotly.express as px
import plotly.graph_objects as go
import webbrowser
from threading import Timer
from flask import Flask, request, jsonify, send_from_directory, session
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__, static_folder='static', static_url_path='')
app.secret_key = 'super_secret_key_change_in_production'

DATABASE = 'users.db'

def init_db():
    with sqlite3.connect(DATABASE) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                is_admin INTEGER DEFAULT 0
            )
        ''')
        conn.commit()

init_db()

# Load model data
MODEL_PATH = 'models/model_data.joblib'
model_data = None
best_model = None
encoders = None
median_kms = None
features_list = None

def normalize_car_name(car_name):
    if car_name is None:
        return ''
    if not isinstance(car_name, str):
        car_name = str(car_name)
    return ' '.join(car_name.strip().lower().split())


def resolve_car_name(car_name, known_names):
    normalized_input = normalize_car_name(car_name)
    if not normalized_input:
        return ''

    normalized_known_names = [normalize_car_name(name) for name in known_names]
    if normalized_input in normalized_known_names:
        return normalized_input

    matches = get_close_matches(normalized_input, normalized_known_names, n=1, cutoff=0.6)
    if matches:
        return matches[0]

    return normalized_input


def map_to_brand(car_name):
    name = normalize_car_name(car_name)
    premium_brands = ['toyota', 'honda', 'hyundai', 'bmw', 'audi', 'mercedes', 'maruti', 'tata', 'mahindra', 'ford', 'volkswagen', 'kia', 'renault']
    
    # Direct check
    for brand in premium_brands:
        if brand in name:
            return brand
            
    # Model mapping
    toyota_models = ['fortuner', 'innova', 'corolla', 'etios', 'camry', 'land cruiser', 'yaris', 'glanza']
    honda_models = ['city', 'brio', 'amaze', 'jazz', 'activa', 'civic', 'cr-v', 'wr-v']
    hyundai_models = ['i20', 'i10', 'eon', 'xcent', 'elantra', 'creta', 'verna', 'venue', 'santro', 'tucson', 'aura']
    maruti_models = ['swift', 'baleno', 'dzire', 'wagon r', 'alto', 'ertiga', 'brezza', 'celerio', 'ignis', 's-cross', 'ciaz', 'omni', 'eeco']
    tata_models = ['nexon', 'harrier', 'tiago', 'safari', 'punch', 'altroz', 'tigor', 'hexa', 'indica']
    mahindra_models = ['scorpio', 'thar', 'xuv500', 'xuv700', 'bolero', 'xuv300', 'tuv300', 'kuv100', 'marazzo']
    
    for model in toyota_models:
        if model in name:
            return 'toyota'
    for model in honda_models:
        if model in name:
            return 'honda'
    for model in hyundai_models:
        if model in name:
            return 'hyundai'
    for model in maruti_models:
        if model in name:
            return 'maruti'
    for model in tata_models:
        if model in name:
            return 'tata'
    for model in mahindra_models:
        if model in name:
            return 'mahindra'
            
    return 'other'

def load_model():
    global model_data, best_model, encoders, median_kms, features_list
    try:
        if os.path.exists(MODEL_PATH):
            model_data = joblib.load(MODEL_PATH)
            best_model = model_data['model']
            encoders = model_data['encoders']
            median_kms = model_data['median_kms']
            features_list = model_data['features_list']
            print("Successfully loaded model and encoders from", MODEL_PATH)
        else:
            print("Model path does not exist yet. Please run train.py first.")
    except Exception as e:
        print("Error loading model data:", e)
        traceback.print_exc()

# Load the model on start
load_model()

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/login')
def login_page():
    return send_from_directory(app.static_folder, 'login.html')

@app.route('/register')
def register_page():
    return send_from_directory(app.static_folder, 'register.html')

@app.route('/admin')
def admin_page():
    return send_from_directory(app.static_folder, 'admin.html')

@app.route('/api/register', methods=['POST'])
def register():
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')
    
    if not username or not password:
        return jsonify({'error': 'Username and password are required'}), 400
        
    password_hash = generate_password_hash(password)
    
    try:
        with sqlite3.connect(DATABASE) as conn:
            cursor = conn.cursor()
            # First user to register becomes admin
            cursor.execute('SELECT COUNT(*) FROM users')
            user_count = cursor.fetchone()[0]
            is_admin = 1 if user_count == 0 else 0
            
            cursor.execute('INSERT INTO users (username, password_hash, is_admin) VALUES (?, ?, ?)',
                           (username, password_hash, is_admin))
            conn.commit()
        return jsonify({'success': True, 'message': 'Registration successful'})
    except sqlite3.IntegrityError:
        return jsonify({'error': 'Username already exists'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/login', methods=['POST'])
def login():
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')
    
    with sqlite3.connect(DATABASE) as conn:
        cursor = conn.cursor()
        cursor.execute('SELECT id, username, password_hash, is_admin FROM users WHERE username = ?', (username,))
        user = cursor.fetchone()
        
        if user and check_password_hash(user[2], password):
            session['user_id'] = user[0]
            session['username'] = user[1]
            session['is_admin'] = bool(user[3])
            return jsonify({
                'success': True, 
                'user': {'username': user[1], 'is_admin': bool(user[3])}
            })
        else:
            return jsonify({'error': 'Invalid username or password'}), 401

@app.route('/api/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify({'success': True})

@app.route('/api/user_status', methods=['GET'])
def user_status():
    if 'user_id' in session:
        return jsonify({
            'logged_in': True,
            'user': {
                'username': session.get('username'),
                'is_admin': session.get('is_admin')
            }
        })
    return jsonify({'logged_in': False})

@app.route('/api/admin/users', methods=['GET'])
def admin_users():
    if not session.get('is_admin'):
        return jsonify({'error': 'Unauthorized'}), 403
        
    with sqlite3.connect(DATABASE) as conn:
        cursor = conn.cursor()
        cursor.execute('SELECT id, username, is_admin FROM users')
        users = cursor.fetchall()
        user_list = [{'id': u[0], 'username': u[1], 'is_admin': bool(u[2])} for u in users]
        
    return jsonify({'success': True, 'users': user_list})

@app.route('/api/admin/users/<int:user_id>', methods=['DELETE'])
def delete_user(user_id):
    if not session.get('is_admin'):
        return jsonify({'error': 'Unauthorized'}), 403
    
    # Prevent deleting yourself
    if session.get('user_id') == user_id:
        return jsonify({'error': 'Cannot delete your own account'}), 400
        
    with sqlite3.connect(DATABASE) as conn:
        cursor = conn.cursor()
        cursor.execute('DELETE FROM users WHERE id = ?', (user_id,))
        conn.commit()
        
    return jsonify({'success': True})

@app.route('/api/stats', methods=['GET'])
def get_stats():
    global model_data
    if model_data is None:
        load_model()
    
    if model_data is None:
        return jsonify({'error': 'Model has not been trained yet. Please run train.py.'}), 500
        
    try:
        # Return basic stats and evaluation metrics for display
        metrics_base = {k: float(v) for k, v in model_data['metrics_base'].items()}
        metrics_tuned = {k: float(v) for k, v in model_data['metrics_tuned'].items()}
        
        best_params = {}
        for k, v in model_data['best_params'].items():
            if isinstance(v, (np.integer, int)):
                best_params[k] = int(v)
            elif isinstance(v, (np.floating, float)):
                best_params[k] = float(v)
            else:
                best_params[k] = v

        return jsonify({
            'success': True,
            'metrics_base': metrics_base,
            'metrics_tuned': metrics_tuned,
            'best_params': best_params,
            'car_name_choices': model_data.get('car_name_choices', []),
            'unique_car_names': sorted(model_data['unique_car_names']),
            'unique_fuel_types': model_data['unique_fuel_types'],
            'unique_seller_types': model_data['unique_seller_types'],
            'unique_transmissions': model_data['unique_transmissions'],
            'unique_owners': [int(o) for o in model_data['unique_owners']]
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    global model_data, best_model, encoders, median_kms, features_list
    if best_model is None or encoders is None:
        load_model()
        
    if best_model is None or encoders is None:
        return jsonify({'error': 'Model has not been trained yet. Please run train.py.'}), 500
        
    try:
        data = request.get_json()
        
        car_name = normalize_car_name(data.get('car_name'))
        year = int(data.get('year'))
        present_price = float(data.get('present_price'))
        kms_driven = float(data.get('kms_driven'))
        fuel_type = data.get('fuel_type', '').strip()
        seller_type = data.get('seller_type', '').strip()
        transmission = data.get('transmission', '').strip()
        owner = int(data.get('owner'))
        
        if not car_name:
            return jsonify({'error': 'Car model name is required.'}), 400
        
        # 1. Feature Engineering (as defined in requirements)
        # Car_Age = 2025 - Year
        car_age = 2025 - year
        
        # Mileage_per_Year = Kms_Driven / (Car_Age + 1)
        mileage_per_year = kms_driven / (car_age + 1)
        
        # Premium_Brand = 1 if Toyota, Honda, Hyundai, BMW, Audi, Mercedes, else 0
        brand = map_to_brand(car_name)
        premium_brand = 1 if brand in ['toyota', 'honda', 'hyundai', 'bmw', 'audi', 'mercedes'] else 0
        
        # High_Mileage = 1 if Kms_Driven > median_kms, else 0
        high_mileage = 1 if kms_driven > median_kms else 0
        
        # 2. Data Transformation (Label Encoding)
        # Resolve the submitted car name to the closest known model name before encoding.
        try:
            known_car_names = list(encoders['Car_Name'].classes_)
            resolved_car_name = resolve_car_name(car_name, known_car_names)
            encoded_car_name = int(encoders['Car_Name'].transform([resolved_car_name])[0])
        except Exception:
            encoded_car_name = 0
            
        try:
            encoded_fuel = int(encoders['Fuel_Type'].transform([fuel_type])[0])
        except Exception:
            encoded_fuel = 0
            
        try:
            encoded_seller = int(encoders['Seller_Type'].transform([seller_type])[0])
        except Exception:
            encoded_seller = 0
            
        try:
            encoded_trans = int(encoders['Transmission'].transform([transmission])[0])
        except Exception:
            encoded_trans = 0
            
        # 3. Create Feature Array matching features_list order:
        # ['Car_Name', 'Present_Price', 'Kms_Driven', 'Fuel_Type', 'Seller_Type', 'Transmission', 'Owner', 'Car_Age', 'Mileage_per_Year', 'Premium_Brand', 'High_Mileage']
        features = np.array([[
            encoded_car_name,
            present_price,
            kms_driven,
            encoded_fuel,
            encoded_seller,
            encoded_trans,
            owner,
            car_age,
            mileage_per_year,
            premium_brand,
            high_mileage
        ]])
        
        # 4. Predict
        predicted_price = float(best_model.predict(features)[0])
        
        # Ensure predicted price is positive
        predicted_price = max(0.01, predicted_price)
        
        # Calculate prediction interval from individual trees
        try:
            tree_preds = [tree.predict(features)[0] for tree in best_model.estimators_]
            lower_bound = max(0.01, float(np.percentile(tree_preds, 10)))
            upper_bound = max(0.01, float(np.percentile(tree_preds, 90)))
            
            # Ensure logical consistency with predictions
            if lower_bound > predicted_price:
                lower_bound = predicted_price * 0.85
            if upper_bound < predicted_price:
                upper_bound = predicted_price * 1.15
        except Exception:
            lower_bound = max(0.01, predicted_price * 0.85)
            upper_bound = predicted_price * 1.15

        # Create response details
        return jsonify({
            'success': True,
            'predicted_price': round(predicted_price, 2),
            'prediction_interval': {
                'lower': round(lower_bound, 2),
                'upper': round(upper_bound, 2)
            },
            'engineered_features': {
                'car_age': car_age,
                'mileage_per_year': round(mileage_per_year, 2),
                'premium_brand': premium_brand,
                'high_mileage': high_mileage,
                'brand_detected': brand.capitalize(),
                'resolved_car_name': resolved_car_name if 'resolved_car_name' in locals() else car_name
            }
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400

@app.route('/api/charts/<chart_type>', methods=['GET'])
def get_chart(chart_type):
    global model_data
    try:
        df = pd.read_csv('assests/car data.csv')
        
        if chart_type == 'distribution':
            fig = px.histogram(df, x='Selling_Price', title='',
                               color_discrete_sequence=['#3b82f6'], nbins=30)
            fig.update_layout(bargap=0.1)
        elif chart_type == 'boxplots':
            fig = px.box(df, x='Fuel_Type', y='Selling_Price', color='Transmission',
                         title='', color_discrete_sequence=['#3b82f6', '#10b981'])
        elif chart_type == 'scatters':
            fig = px.scatter(df, x='Kms_Driven', y='Selling_Price', color='Fuel_Type',
                             title='', opacity=0.7)
        elif chart_type == 'heatmap':
            # Select only numerical columns
            num_cols = df.select_dtypes(include=[np.number])
            corr = num_cols.corr()
            fig = px.imshow(corr, text_auto=True, title='', color_continuous_scale='Blues')
        elif chart_type == 'importance':
            if model_data is None:
                load_model()
            best_model = model_data['model']
            features_list = model_data['features_list']
            importances = best_model.feature_importances_
            
            imp_df = pd.DataFrame({'Feature': features_list, 'Importance': importances})
            imp_df = imp_df.sort_values(by='Importance', ascending=True)
            
            fig = px.bar(imp_df, x='Importance', y='Feature', orientation='h',
                         title='', color_discrete_sequence=['#8b5cf6'])
            fig.update_layout(xaxis_title='Relative Importance', yaxis_title='')
        else:
            return jsonify({'error': 'Invalid chart type'}), 400

        # Update layout for cleaner look
        fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', 
                          margin=dict(t=10, b=40, l=10, r=10))
        
        return fig.to_json(), 200, {'Content-Type': 'application/json'}
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    ssl_context = None
    if os.path.exists('cert.pem') and os.path.exists('key.pem'):
        ssl_context = ('cert.pem', 'key.pem')
        print("Starting Flask app with SSL/HTTPS context.")
    else:
        ssl_context = None
        print("SSL certificate files (cert.pem, key.pem) not found. Starting with HTTP.")

    app.run(host='127.0.0.1', port=5000, debug=True, ssl_context=ssl_context)
