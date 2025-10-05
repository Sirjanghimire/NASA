from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib
import matplotlib.pyplot as plt
import io
import base64
import os

# --- FIX for Matplotlib in a web server thread ---
matplotlib.use('Agg')

# --- Initialize Flask App ---
app = Flask(__name__)

# --- Load Trained Objects ---
try:
    # For Render deployment, use relative paths
    model = joblib.load('saved_model/exoplanet_xgb_model.joblib')
    scaler = joblib.load('saved_model/scaler.joblib')
    label_encoder = joblib.load('saved_model/label_encoder.joblib')
    model_columns = joblib.load('saved_model/input_columns.joblib')
    print("✅ Model and other assets loaded successfully!")
except FileNotFoundError as e:
    print(f"🔴 Error loading model files: {e}")
    # Create dummy model for testing if files not found
    model = None
    scaler = None
    label_encoder = None
    model_columns = None

# --- SHAP Explainer ---
explainer = shap.TreeExplainer(model) if model else None


# --- Routes ---
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        json_data = request.get_json(force=True)
        data = pd.DataFrame(json_data, index=[0])
        data = data[model_columns]
        scaled_data = scaler.transform(data)

        prediction_encoded = model.predict(scaled_data)
        prediction_proba = model.predict_proba(scaled_data)

        prediction = label_encoder.inverse_transform(prediction_encoded)[0]
        confidence = np.max(prediction_proba) * 100
        class_index = prediction_encoded[0]

        # --- Generate SHAP Explanation Plot ---
        shap_explanation = explainer(scaled_data)
        shap_values_for_class = shap_explanation[:, :, class_index]

        # Create the force plot
        fig = shap.force_plot(
            shap_values_for_class.base_values[0],
            shap_values_for_class.values[0],
            data.iloc[0],
            matplotlib=True,
            show=False
        )

        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight')
        buf.seek(0)

        plot_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close(fig)  # Close the specific figure to free memory

        response = {
            'prediction': prediction,
            'confidence': f"{confidence:.2f}%",
            'shap_plot': plot_base64
        }

        return jsonify(response)

    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/health')
def health():
    """Health check endpoint for Render"""
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})


# --- Run the App ---
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)