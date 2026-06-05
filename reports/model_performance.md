# ArthaAI: Overbudget Detection Model Performance

## Executive Summary
The ArthaAI model aims to detect whether a user is "Overbudget (Boros)" or "On Track (Aman)" based on their financial transaction history. This is a binary classification problem critical for personal financial planning assistance.

## Data & Features
- **Data Source**: `main_data.csv`
- **Features Used**:
  - `credit_limit_rupiah` (Float): The user's total credit card limit in Rupiah.
  - `total_spending` (Float): The user's total spending.
  - `transaction_count` (Int): The number of transactions made.
- **Target Variable**: `overbudget` (Boolean -> Integer 0/1)

## Architecture
The Deep Learning architecture uses TensorFlow/Keras with the Functional API:
1. **Input Layer**: 3 numerical features.
2. **Hidden Layer 1**: Dense layer with 16 neurons, ReLU activation.
3. **Hidden Layer 2**: Dense layer with 8 neurons, ReLU activation.
4. **Output Layer**: Dense layer with 1 neuron, Sigmoid activation.

The features are normalized using `StandardScaler` to ensure large variance distributions (like millions in Rupiah) do not overpower smaller distributions (like transaction counts).

## Training Results
- **Loss Function**: Binary Cross-Entropy
- **Optimizer**: Adam
- **Metrics**: Accuracy
- **Early Stopping**: A custom callback halts training automatically once validation accuracy reaches or exceeds 90%.

During evaluation, the model reached the **90% accuracy threshold by Epoch 2**, achieving a validation accuracy of **~93.6%**. 

## Recommendations & Production Considerations
1. **Model Simplicity**: The rapid convergence (2 epochs to >90%) indicates the relationship between features and the target is mathematically straightforward. If more complex behaviors need to be modeled, additional features (e.g., spending categories, transaction frequency) should be introduced.
2. **Artifact Exporting**: For inference, both the Keras model (`arthaplan_model.keras`) and the `StandardScaler` parameters (`scaler.pkl`) are now exported. Both must be present for the inference script to make accurate predictions.
