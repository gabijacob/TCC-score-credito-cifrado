import numpy as np
import time

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    brier_score_loss,
    average_precision_score
)

def evaluate_model(y_test, y_pred, y_prob):
    """
    Calculate classification metrics for a binary classification model.

    Args:
        y_test: True labels.
        y_pred: Predicted binary labels.
        y_prob: Predicted probabilities for the positive class.

    Returns:
        Dictionary containing the evaluation metrics.
    """

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "Average Precision": average_precision_score(y_test, y_prob),
        "Brier Score": brier_score_loss(y_test, y_prob)
    }

    return metrics

def print_metrics(metrics, model_name="Model"):
    """
    Print classification metrics in a formatted way.

    Args:
        metrics: Dictionary containing the evaluation metrics.
        model_name: Name of the model being evaluated.
    """

    print(f"\n----- Metrics - {model_name} -----")

    for metric, value in metrics.items():
        print(f"{metric}: {value:0.4f}")

def print_confusion_matrix(y_test, y_pred, model_name="Model"):
    """
    Calculate and print the confusion matrix and classification rates.

    Args:
        y_test: True labels.
        y_pred: Predicted binary labels.
        model_name: Name of the model being evaluated.

    Returns:
        Tuple containing normalized TN, FP, FN and TP rates.
    """

    # Confusion matrix with absolute values
    true_negative, false_positive, false_negative, true_positive = (
        confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    )

    # Normalize the confusion matrix by true labels
    tn_rate, fp_rate, fn_rate, tp_rate = (
        confusion_matrix(y_test, y_pred, labels=[0, 1], normalize="true").ravel()
    )

    num_samples = len(y_test)
    num_positive = sum(y_test)

    print(f"\n----- Confusion Matrix - {model_name} -----")

    print(f"Number of test samples: {num_samples}")
    print(f"Number of positive samples: {num_positive}\n")

    print("Absolute values:")
    print(f"True Negative (TN): {true_negative}")
    print(f"False Positive (FP): {false_positive}")
    print(f"False Negative (FN): {false_negative}")
    print(f"True Positive (TP): {true_positive}\n")

    print("Normalized rates:")
    print(f"True Negative rate: {tn_rate:.4f}")
    print(f"False Positive rate: {fp_rate:.4f}")
    print(f"False Negative rate: {fn_rate:.4f}")
    print(f"True Positive rate: {tp_rate:.4f}")

    return tn_rate, fp_rate, fn_rate, tp_rate


def print_leaf_probabilities(model, model_name="Model"):
    """
    Calculate and print the default probability for each leaf
    of a decision tree.

    Args:
        model: Trained decision tree model.
        model_name: Name of the model being evaluated.
    """

    print(f"\n{model_name} - default probability per leaf:")

    tree = model.tree_
    class_index = list(model.classes_).index(1)

    for node_id in range(tree.node_count):
        left = tree.children_left[node_id]
        right = tree.children_right[node_id]

        # Verify if the node is a leaf
        if left == right:
            values = tree.value[node_id][0]

            # Probability of class 1 (default)
            probability = values[class_index] / values.sum()

            print(
                f"Tree {node_id}: "
                f"P(default) = {probability:.4f} "
                f"({probability * 100:.2f}%)"
            )

def print_logistic_regression_coefficients(model, feature_names, model_name="Model"):
    """
    Print the coefficients and intercept of a logistic regression model.

    Args:
        model: Trained logistic regression model.
        feature_names: Names of the input features.
        model_name: Name of the model being evaluated.
    """

    print(f"\n----- Coefficients - {model_name} -----")

    coefficients = model.coef_.ravel()

    for feature, coefficient in zip(feature_names, coefficients):
        print(f"{feature}: {coefficient:.6f}")

    print(f"\nIntercept: {model.intercept_[0]:.6f}")
    
def execute_and_measure_time(model, x_test, method, repetitions=10, fhe=False):
    execution_times = []
    results = []

    predict_function = getattr(model, method)

    for _ in range(repetitions):
        time_begin = time.perf_counter()

        if fhe:
            result = predict_function(x_test, fhe="execute")
        else:
            result = predict_function(x_test)

        execution_times.append(time.perf_counter() - time_begin)
        results.append(result)

    mean_time = np.mean(execution_times) / len(x_test)
    std_time = np.std(execution_times, ddof=1) / len(x_test)

    return mean_time, std_time, results