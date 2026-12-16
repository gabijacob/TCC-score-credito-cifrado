import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
import time

from concrete.ml.sklearn import DecisionTreeClassifier as ConcreteDecisionTreeClassifier
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import export_text, plot_tree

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
# Straitify to guarantee same proportions of defaults in train and test
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42, stratify=y)

# Find best hyper parameters for our Concrete model (cross-validation)
param_grid = {
    "max_depth": [3, 5, 8],
    "min_samples_leaf": [5, 20, 50],
    "min_samples_split": [10, 50],
    "max_features": [None, "sqrt"],
}

grid_search = GridSearchCV(
    ConcreteDecisionTreeClassifier(n_bits=6),
    param_grid,
    cv=3,
    scoring="average_precision",
    error_score="raise",
    n_jobs=1,
)

gs_results = grid_search.fit(x_train, y_train)
print("Best hyper parameters:", gs_results.best_params_)
print("Best score:", gs_results.best_score_)

# Build the model with best hyper parameters
model = ConcreteDecisionTreeClassifier(
    max_features=gs_results.best_params_["max_features"],
    min_samples_leaf=gs_results.best_params_["min_samples_leaf"],
    min_samples_split=gs_results.best_params_["min_samples_split"],
    max_depth=gs_results.best_params_["max_depth"],
    n_bits=6,)

# Train both models
concreteml_model, sklearn_model = model.fit_benchmark(x_train, y_train)

# --------- Execution Times ---------

REPETITIONS = 10

# Sklearn
mean_time_sklearn, std_time_sklearn, results_sklearn = execute_and_measure_time(
    sklearn_model, x_test, method="predict", repetitions=REPETITIONS)

mean_time_prob_sklearn, std_time_prob_sklearn, results_prob_sklearn = execute_and_measure_time(
    sklearn_model, x_test, method="predict_proba", repetitions=REPETITIONS)

# Concrete-ML (quantized but plaintext)
mean_time_concrete, std_time_concrete, results_concrete = execute_and_measure_time(
    concreteml_model, x_test, method="predict", repetitions=REPETITIONS)

mean_time_prob_concrete, std_time_prob_concrete, results_prob_concrete = execute_and_measure_time(
    concreteml_model, x_test, method="predict_proba", repetitions=REPETITIONS)

# Store predictions
y_pred_sklearn = results_sklearn[0]
y_prob_sklearn = results_prob_sklearn[0][:, 1]

y_pred_concrete = results_concrete[0]
y_prob_concrete = results_prob_concrete[0][:, 1]

print("\n-------- Execution Times --------")

print("\nSklearn:")
print(f"predict:       {mean_time_sklearn:.6f} ± {std_time_sklearn:.6f} seconds per sample")
print(f"predict_proba: {mean_time_prob_sklearn:.6f} ± {std_time_prob_sklearn:.6f} seconds per sample")

print("\nConcrete-ML:")
print(f"predict:       {mean_time_concrete:.6f} ± {std_time_concrete:.6f} seconds per sample")
print(f"predict_proba: {mean_time_prob_concrete:.6f} ± {std_time_prob_concrete:.6f} seconds per sample")

# --------- Metrics ---------

# Evaluate both models
sklearn_metrics = evaluate_model(y_test, y_pred_sklearn, y_prob_sklearn)
concrete_metrics = evaluate_model(y_test, y_pred_concrete, y_prob_concrete)

# Print metrics
print_metrics(sklearn_metrics, "Sklearn")
print_metrics(concrete_metrics, "Concrete")

# Confusion matrices
print_confusion_matrix(y_test, y_pred_sklearn, "Sklearn")
print_confusion_matrix(y_test, y_pred_concrete, "Concrete")

# --------- Visualize the tree ---------

# Complete decision tree
plt.figure(figsize=(24, 12))

plot_tree(
    sklearn_model,
    feature_names=features,
    class_names=["Adimplente", "Inadimplente"],
    filled=True,
    rounded=True,
    fontsize=8)

plt.title("Decision Tree - Credit Score (Complete)")
plt.savefig("decision_tree_complete.png", dpi=300, bbox_inches="tight")
plt.show()

# --------- FHE ---------

# Compiling the model
time_begin = time.time()
circuit = concreteml_model.compile(x_train)
print(f"Compilation time: {time.time() - time_begin:.2f} seconds")

print(f"Generating a key for an {circuit.graph.maximum_integer_bit_width()}-bit circuit")

time_begin = time.time()
circuit.client.keygen(force=False)
print(f"Key generation time: {time.time() - time_begin:.2f} seconds")

# Reduce sample size
FHE_SAMPLES = 100

x_test_fhe = x_test[:FHE_SAMPLES]
y_pred = y_pred_concrete[:FHE_SAMPLES]
y_reference = y_test[:FHE_SAMPLES]

# Execute and measure FHE predictions
mean_time_fhe, std_time_fhe, results_fhe = execute_and_measure_time(
    concreteml_model, x_test_fhe, method="predict", repetitions=REPETITIONS, fhe=True)

mean_time_prob_fhe, std_time_prob_fhe, results_prob_fhe = execute_and_measure_time(
    concreteml_model, x_test_fhe, method="predict_proba", repetitions=REPETITIONS, fhe=True)

# Store predictions
y_pred_fhe = results_fhe[0]
y_prob_fhe = results_prob_fhe[0][:, 1]

# Print execution times
print("\nFHE:")
print(f"predict:       {mean_time_fhe:.6f} ± {std_time_fhe:.6f} seconds per sample")
print(f"predict_proba: {mean_time_prob_fhe:.6f} ± {std_time_prob_fhe:.6f} seconds per sample")

# Calculate credit scores from FHE probabilities
score_fhe = ((1 - y_prob_fhe) * 1000).round().astype(int)

# Check prediction FHE vs plaintext
print(f"Ground truth:        {y_reference.to_numpy()}")
print(f"Prediction Concrete: {y_pred}")
print(f"Prediction FHE:      {y_pred_fhe}")

print(
    f"{np.sum(np.asarray(y_pred_fhe).ravel() == np.asarray(y_pred).ravel())}/"
    f"{FHE_SAMPLES} predictions are similar between the FHE model and the clear Concrete model."
)

# --------- Final Credit Score Results ---------

# Calculate credit scores from default probabilities
score_sklearn = ((1 - y_prob_sklearn) * 1000).round().astype(int)
score_concrete = ((1 - y_prob_concrete) * 1000).round().astype(int)

# Display the first 10 test samples with scores
results = x_test_fhe.copy()
results["Actual Status"] = y_reference.map({0: "Adimplente", 1: "Inadimplente"})
results["Credit Score (Sklearn)"] = score_sklearn[:FHE_SAMPLES]
results["Credit Score (Concrete)"] = score_concrete[:FHE_SAMPLES]
results["Credit Score (FHE)"] = score_fhe

print("\nCredit scores for the first 10 test samples:")
print(results.to_string(index=False))