from flask import Flask, render_template, request, jsonify
import pandas as pd
import json
import os
from datetime import datetime
from flask_cors import cross_origin
from house_price_prediction import load_latest_model

app = Flask(__name__)

# Load the latest model using the function from house_price_prediction.py
try:
    model = load_latest_model('saved_models')
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {str(e)}")
    model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
@cross_origin()
def predict():
    try:
        data = request.get_json()
        # Prepare the input DataFrame in the same way as get_user_input()
        input_df = pd.DataFrame([{
            'property_type': data.get('property_type', 'House'),
            'location': data.get('location', 'Johar Town'),
            'city': data.get('city', 'Lahore'),
            'province_name': data.get('province', 'Punjab'),
            'latitude': float(data.get('latitude', 31.4822)),
            'longitude': float(data.get('longitude', 74.3532)),
            'baths': int(data.get('baths', 2)),
            'bedrooms': int(data.get('bedrooms', 3)),
            'Area Size': float(data.get('area_size', 5))
        }])

        prediction = model.predict(input_df)[0]

        return jsonify({
            'success': True,
            'prediction': f"{prediction:,.2f} PKR"
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True)