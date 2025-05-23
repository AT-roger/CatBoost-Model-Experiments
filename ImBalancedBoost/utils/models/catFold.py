from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, 
    confusion_matrix, 
    roc_auc_score, 
    average_precision_score, 
    f1_score, 
    classification_report
)
from utils.models.catBinaryClassfication import *
from catboost import CatBoostClassifier, Pool
import numpy as np
import pandas as pd

def catFold(
    df: pd.DataFrame,
    target_column: str,
    num_folds: int,
    cat_features: list,
    params: dict,
    labels: list
) -> None:
    """
    Performs stratified K-fold cross-validation with CatBoost using a custom loss function.

    Parameters:
    -----------
    df : pd.DataFrame
        The complete dataset containing features and the target column.

    target_column : str
        The name of the target column for binary classification.

    num_folds : int
        The number of folds for StratifiedKFold cross-validation.

    cat_features : list
        List of categorical feature column names or indices for CatBoost.

    params : dict
        Dictionary of CatBoost hyperparameters (e.g., iterations, depth, learning_rate).

    labels : list
        Label names for classes in format [negative_label, positive_label].

    Returns:
    --------
    None
        Prints evaluation metrics and confusion matrix plots for each fold.
    """
    
    X = df.drop(columns=[target_column])
    y = df[target_column]

    kfold = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)

    accuracies = []
    roc_aucs = []
    pr_aucs = []
    f1_class1s = []
    f1_macros = []
    sensitivities = []
    specificities = []

    fold = 1

    print("Initial positive class ratio: {:.6f}%".format(100 * np.sum(y == 1) / len(y)))

    for train_idx, valid_idx in kfold.split(X, y):
        print(f"\n================== Fold {fold} ==================\n")
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]

        train_pos_pct = 100 * np.sum(y_train == 1) / len(y_train)
        valid_pos_pct = 100 * np.sum(y_valid == 1) / len(y_valid)

        print(f"Train - Positive class: {np.sum(y_train == 1)} samples ({train_pos_pct:.6f}%)")
        print(f"Valid - Positive class: {np.sum(y_valid == 1)} samples ({valid_pos_pct:.6f}%)")

        eval_pool = Pool(data=X_valid, label=y_valid, cat_features=cat_features)

        model = CatBoostClassifier(
            random_seed=42,
            loss_function=BalancedLoglossObjective(),
            eval_metric='Logloss',
            **params
        )
        
        model.fit(
            X_train, y_train,
            eval_set=eval_pool,
            cat_features=cat_features,
            verbose=False
        )

        y_pred = model.predict(X_valid)
        y_scores = model.predict_proba(X_valid)[:, 1]

        acc = accuracy_score(y_valid, y_pred)
        roc_auc = roc_auc_score(y_valid, y_scores)
        pr_auc = average_precision_score(y_valid, y_scores)
        f1_class1 = f1_score(y_valid, y_pred, pos_label=1)
        f1_macro = f1_score(y_valid, y_pred, average='macro')

        cm = confusion_matrix(y_valid, y_pred)
        tn, fp, fn, tp = cm.ravel()

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

        sensitivities.append(sensitivity)
        specificities.append(specificity)
        accuracies.append(acc)
        roc_aucs.append(roc_auc)
        pr_aucs.append(pr_auc)
        f1_class1s.append(f1_class1)
        f1_macros.append(f1_macro)

        print(f"Accuracy:              {acc:.4f}")
        print(f"ROC-AUC:               {roc_auc:.4f}")
        print(f"Precision-Recall AUC:  {pr_auc:.4f}")
        print(f"F1 (class 1):          {f1_class1:.4f}")
        print(f"F1 macro:              {f1_macro:.4f}")
        print(f"Sensitivity (Recall):  {sensitivity:.4f}")
        print(f"Specificity:           {specificity:.4f}")
        print("\nDetailed classification report:\n")
        print(classification_report(y_valid, y_pred, target_names=labels))
        fold += 1

    print("\n===== AVERAGE METRICS ACROSS FOLDS =====")
    print(f"Mean Accuracy:         {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}")
    print(f"Mean ROC-AUC:          {np.mean(roc_aucs):.4f} ± {np.std(roc_aucs):.4f}")
    print(f"Mean PR-AUC:           {np.mean(pr_aucs):.4f} ± {np.std(pr_aucs):.4f}")
    print(f"Mean F1 (class 1):     {np.mean(f1_class1s):.4f} ± {np.std(f1_class1s):.4f}")
    print(f"Mean F1 macro:         {np.mean(f1_macros):.4f} ± {np.std(f1_macros):.4f}")
    print(f"Mean Sensitivity:      {np.mean(sensitivities):.4f} ± {np.std(sensitivities):.4f}")
    print(f"Mean Specificity:      {np.mean(specificities):.4f} ± {np.std(specificities):.4f}")
