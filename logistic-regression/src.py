import numpy as np
import pandas as pd
import sys
import time

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression

from concrete.ml.sklearn import LogisticRegression as ConcreteLogisticRegression

# Add project root to Python module search path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils import *

# --------- Training the model ---------

# Dataset path
file_path = (Path(__file__).resolve().parent.parent/"database"/ "database.xls")

# Getting the data
df = pd.read_excel(file_path, header=1)

# Selecting all features except for ID and target
features = [
    col for col in df.columns
    if col not in ["ID", "default payment next month"]
]

x = df[features].astype("float64")

# Selecting expected output
y = df["default payment next month"]

# Splitting data in train (70%) and test (30%)
# Stratify to guarantee same proportions of defaults in train and test
x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# Keep original test data for the final table
x_test_original = x_test.copy()

# Normalize the features
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# --------- Train the models ---------

sklearn_model = SklearnLogisticRegression(max_iter=1000, random_state=42)
sklearn_model.fit(x_train, y_train)

concrete_logr = ConcreteLogisticRegression(n_bits=8)
concrete_logr.fit(x_train, y_train)

# --------- Execution Times ---------

REPETITIONS = 10

mean_time_sklearn, std_time_sklearn, results_sklearn = execute_and_measure_time(
    sklearn_model, x_test, method="predict", repetitions=REPETITIONS)

mean_time_prob_sklearn, std_time_prob_sklearn, results_prob_sklearn = execute_and_measure_time(
    sklearn_model, x_test, method="predict_proba", repetitions=REPETITIONS)

mean_time_concrete, std_time_concrete, results_concrete = execute_and_measure_time(
    concrete_logr, x_test, method="predict", repetitions=REPETITIONS)

mean_time_prob_concrete, std_time_prob_concrete, results_prob_concrete = execute_and_measure_time(
    concrete_logr, x_test, method="predict_proba", repetitions=REPETITIONS)

print("\nExecution Times")
print(f"Sklearn predict: {mean_time_sklearn:.4f} ± {std_time_sklearn:.4f} seconds per sample")
print(f"Sklearn predict_proba: {mean_time_prob_sklearn:.4f} ± {std_time_prob_sklearn:.4f} seconds per sample")
print(f"Concrete predict: {mean_time_concrete:.4f} ± {std_time_concrete:.4f} seconds per sample")
print(f"Concrete predict_proba: {mean_time_prob_concrete:.4f} ± {std_time_prob_concrete:.4f} seconds per sample")

# --------- Metrics ---------

# Use predictions from execution time measurements
y_pred_sklearn = results_sklearn[0]
y_prob_sklearn = results_prob_sklearn[0][:, 1]

y_pred_q = results_concrete[0]
y_proba_q = results_prob_concrete[0][:, 1]

# Evaluate both models
sklearn_metrics = evaluate_model(y_test, y_pred_sklearn, y_prob_sklearn)
concrete_metrics = evaluate_model(y_test, y_pred_q, y_proba_q)

# Print metrics
print_metrics(sklearn_metrics, "Sklearn")
print_metrics(concrete_metrics, "Concrete")

# --------- Logistic Regression Coefficients ---------

print_logistic_regression_coefficients(sklearn_model, features, "Sklearn")
print_logistic_regression_coefficients(concrete_logr, features, "Concrete")

# --------- FHE ---------

# Compile the model to generate an FHE circuit
time_begin = time.perf_counter()
fhe_circuit = concrete_logr.compile(x_train)
print(f"\nCompilation time: {time.perf_counter() - time_begin:.4f} seconds")

# Generate keys
print(f"Generating a key for an "
      f"{fhe_circuit.graph.maximum_integer_bit_width()}-bit circuit")

time_begin = time.perf_counter()
fhe_circuit.client.keygen(force=False)
print(f"Key generation time: {time.perf_counter() - time_begin:.4f} seconds")

FHE_SAMPLES = 100

# Use a subset of the test set for FHE evaluation
x_test_fhe = x_test[:FHE_SAMPLES]
y_test_fhe = y_test.iloc[:FHE_SAMPLES]

# Measure FHE prediction execution time
mean_time_fhe, std_time_fhe, results_fhe = execute_and_measure_time(
    concrete_logr, x_test_fhe, method="predict", repetitions=REPETITIONS, fhe=True)

# Measure FHE probability execution time
mean_time_prob_fhe, std_time_prob_fhe, results_prob_fhe = execute_and_measure_time(
    concrete_logr, x_test_fhe, method="predict_proba", repetitions=REPETITIONS, fhe=True)

print(f"FHE predict: {mean_time_fhe:.4f} ± {std_time_fhe:.4f} seconds per sample")
print(f"FHE predict_proba: {mean_time_prob_fhe:.4f} ± {std_time_prob_fhe:.4f} seconds per sample")

# Use FHE execution results
y_pred_fhe = results_fhe[0]
y_prob_fhe = results_prob_fhe[0][:, 1]

# --------- Compare FHE and plaintext predictions ---------

y_pred_concrete = y_pred_q[:FHE_SAMPLES]

# Count matching predictions
matching_predictions = np.sum(np.asarray(y_pred_fhe).ravel() == np.asarray(y_pred_concrete).ravel())

print(f"\n{matching_predictions}/{FHE_SAMPLES} predictions are similar "
      "between the FHE model and the clear Concrete model.")

# --------- Final Credit Score Results ---------

# Calculate credit scores from default probabilities
score_sklearn = ((1 - y_prob_sklearn) * 1000).round().astype(int)
score_concrete = ((1 - y_proba_q) * 1000).round().astype(int)

# Calculate FHE probabilities for the first 10 samples
SCORE_SAMPLES = 10
score_fhe = ((1 - y_prob_fhe[:SCORE_SAMPLES]) * 1000).round().astype(int)

# Create a DataFrame with the first 10 original test samples
results = x_test_original.iloc[:SCORE_SAMPLES][
    ["LIMIT_BAL", "AGE", "PAY_0", "BILL_AMT1", "PAY_AMT1"]
].copy()

# Add actual default status
results["Situação Real"] = y_test.iloc[:SCORE_SAMPLES].map({0: "Adimplente", 1: "Inadimplente"})

# Add credit scores
results["Credit Score (Sklearn)"] = score_sklearn[:SCORE_SAMPLES]
results["Credit Score (Concrete)"] = score_concrete[:SCORE_SAMPLES]
results["Credit Score (FHE)"] = score_fhe

# Display results
print("\nCredit scores for the first 10 test samples:")
print(results.to_string(index=False))