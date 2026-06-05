import os
import tensorflow as tf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# Setup paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'main_data.csv')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Create models dir if not exists
os.makedirs(MODELS_DIR, exist_ok=True)

class HentikanTraining(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if logs.get('accuracy') >= 0.90:
            print("\nTarget akurasi 90% tercapai, menghentikan proses training!")
            self.model.stop_training = True

def main():
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data file not found at {DATA_PATH}")
        return

    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    
    # Preprocessing
    print("Preprocessing data...")
    X = df[['credit_limit_rupiah', 'total_spending', 'transaction_count']]
    y = df['overbudget'].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Build Model
    print("Building model...")
    inputs = tf.keras.Input(shape=(3,))
    x = tf.keras.layers.Dense(16, activation='relu')(inputs)
    x = tf.keras.layers.Dense(8, activation='relu')(x)
    outputs = tf.keras.layers.Dense(1, activation='sigmoid')(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="ArthaPlan_Model")

    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    # Train Model
    print("Training model...")
    custom_callback = HentikanTraining()
    
    model.fit(X_train_scaled, y_train,
              epochs=50,
              validation_data=(X_test_scaled, y_test),
              callbacks=[custom_callback])

    # Save artifacts
    print("\nSaving artifacts...")
    model_path = os.path.join(MODELS_DIR, 'arthaplan_model.keras')
    scaler_path = os.path.join(MODELS_DIR, 'scaler.pkl')

    model.save(model_path)
    joblib.dump(scaler, scaler_path)

    print(f"Model saved to: {model_path}")
    print(f"Scaler saved to: {scaler_path}")

if __name__ == "__main__":
    main()
