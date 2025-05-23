from catboost import CatBoostClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def catInfo(
    model: CatBoostClassifier,
    X_test: pd.DataFrame,
    y_test: pd.DataFrame,
    labels: list
) -> None:
    """
    Generates a detailed evaluation report and visualization for a binary classifier (e.g., CatBoost).

    Parameters:
    -----------
    model : object
        A trained model with `predict_proba`, `predict`, and `get_evals_result` methods (e.g., CatBoost).
    
    X_test : pd.DataFrame
        The feature matrix for the test dataset.
    
    y_test : pd.Series or np.array
        The true target values for the test set.
    
    labels : list
        List of label names for class 0 and class 1, respectively. 
        Format: [label_for_negative_class, label_for_positive_class]

    Output:
    -------
    Prints performance metrics and classification report.
    Displays:
        1. Training vs. validation log loss curve.
        2. Normalized confusion matrix.
        3. ROC curve with AUC.
        4. Precision-Recall curve with average precision.
    """

    # --- 1) Probabilities and Predictions ---
    y_scores = model.predict_proba(X_test)[:, 1]  # Probability estimates for class 1
    y_pred   = model.predict(X_test)              # Final predicted labels

    # --- 2) Main Numerical Metrics ---
    roc_auc   = roc_auc_score(y_test, y_scores)
    pr_auc    = average_precision_score(y_test, y_scores)
    f1_class1 = f1_score(y_test, y_pred, pos_label=1)
    f1_macro  = f1_score(y_test, y_pred, average='macro')

    print(f"ROC-AUC:              {roc_auc:.4f}")
    print(f"Precision-Recall AUC: {pr_auc:.4f}")
    print(f"F1 Score (class 1):   {f1_class1:.4f}")
    print(f"F1 Score (macro):     {f1_macro:.4f}")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=labels))

    # --- 3) Evaluation history and curve data ---
    history = model.get_evals_result()
    train_loss = history['learn']['Logloss']
    valid_loss = history['validation']['Logloss']

    # ROC curve data
    fpr, tpr, _ = roc_curve(y_test, y_scores)

    # Precision-Recall curve data
    precision, recall, _ = precision_recall_curve(y_test, y_scores)

    # --- 4) Visualization ---
    plt.figure(figsize=(12, 12))

    # Plot 1: Logloss curve
    plt.subplot(2, 2, 1)
    plt.plot(train_loss, label='Train Logloss')
    plt.plot(valid_loss, label='Validation Logloss')
    plt.xlabel('Iteration')
    plt.ylabel('Logloss')
    plt.title('Train vs. Validation Logloss')
    plt.legend()

    # Plot 2: Normalized confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    plt.subplot(2, 2, 2)
    sns.heatmap(cm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title('Normalized Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')

    # Plot 3: ROC Curve
    plt.subplot(2, 2, 3)
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()

    # Plot 4: Precision-Recall Curve
    plt.subplot(2, 2, 4)
    plt.plot(recall, precision, label=f'AP = {pr_auc:.4f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()

    plt.tight_layout()
    plt.show()
