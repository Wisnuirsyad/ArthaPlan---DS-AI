import os
import tensorflow as tf
import pandas as pd
import joblib

# Setup paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODELS_DIR, 'arthaplan_model.keras')
SCALER_PATH = os.path.join(MODELS_DIR, 'scaler.pkl')

# Global variables to hold loaded artifacts
_model = None
_scaler = None

def load_artifacts():
    global _model, _scaler
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        raise FileNotFoundError("Model or scaler not found. Please run train_model.py first.")
    
    if _model is None:
        _model = tf.keras.models.load_model(MODEL_PATH)
    if _scaler is None:
        _scaler = joblib.load(SCALER_PATH)

def prediksi_overbudget(credit_limit: float, total_spending: float, trx_count: int) -> str:
    """
    Predict if a user is overbudget based on their spending and credit limit.
    """
    load_artifacts()

    # Define feature names to match training data and avoid sklearn warnings
    feature_names = ['credit_limit_rupiah', 'total_spending', 'transaction_count']
    
    # Create DataFrame instead of raw numpy array
    data_baru = pd.DataFrame(
        [[credit_limit, total_spending, trx_count]], 
        columns=feature_names
    )

    # Scale the data using the loaded scaler
    data_baru_scaled = _scaler.transform(data_baru)

    # Perform Inference
    hasil_prediksi = _model.predict(data_baru_scaled, verbose=0)

    # Convert probability to status threshold
    status = "BAHAYA (Overbudget)" if hasil_prediksi[0][0] > 0.5 else "AMAN (On Track)"
    
    return status

if __name__ == "__main__":
    print("\n--- TEST INFERENCE ARTHAPLAN ---")
    try:
        result = prediksi_overbudget(5000000, 4500000, 15)
        print("User A (Budget Rp 5.000.000, Pengeluaran Rp 4.500.000, 15 Trx):", result)
    except FileNotFoundError as e:
        print(f"Error: {e}")
