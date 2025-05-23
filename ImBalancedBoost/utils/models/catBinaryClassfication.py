from catboost import CatBoostClassifier, Pool
import numpy as np

class BalancedLoglossObjective(object):
    """
    Custom objective function for CatBoost that adjusts the logloss 
    gradient and hessian to account for class imbalance.

    This objective increases the contribution of minority class (positive class)
    samples by applying a scaling factor equal to (num_negative / num_positive),
    similar to cost-sensitive learning.

    Methods:
    --------
    calc_ders_range(approxes, targets, weights):
        Computes the first and second derivatives (gradients and hessians)
        for each sample to be used during model training.
    """

    def calc_ders_range(self, approxes, targets, weights):
        """
        Calculates the gradient (first derivative) and hessian (second derivative)
        for a custom balanced logloss function.

        Parameters:
        -----------
        approxes : list[float]
            Model raw predictions (logits) for each sample.

        targets : list[int]
            True class labels (0 or 1) for each sample.

        weights : list[float] or None
            Optional sample weights.

        Returns:
        --------
        np.ndarray
            An array of shape (n_samples, 2) where each row contains:
            [gradient, hessian] for the respective sample.
        """
        # Count positive and negative samples
        pos = np.sum(targets == 1)
        neg = np.sum(targets == 0)
        # Calculate the class imbalance ratio
        ratio = neg / pos if pos > 0 else 1.0

        out = np.zeros((targets.shape[0], 2))
        for i, y in enumerate(targets):
            z = approxes[i]
            # Apply sigmoid to get probability from logit
            p = 1.0 / (1.0 + np.exp(-z))
            # Apply higher weight to positive class (minority)
            w = ratio if y == 1 else 1.0

            # Apply additional sample weight if provided
            if weights is not None:
                w *= weights[i]

            # Compute first derivative (gradient)
            der1 = (p - y) * w
            # Compute second derivative (hessian)
            der2 = p * (1.0 - p) * w
            out[i] = der1, der2

        return out

from catboost import CatBoostClassifier, Pool
import pandas as pd

def catboostBinaryClassification(
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    y_valid: pd.DataFrame,
    cat_features: list,
    params: dict
) -> CatBoostClassifier:
    """
    Trains a CatBoostClassifier with custom loss function and internal validation set.

    Parameters:
    -----------
    X_train : pd.DataFrame
        Training feature set.

    y_train : pd.Series or pd.DataFrame
        Training target values.

    X_valid : pd.DataFrame
        Validation feature set.

    y_valid : pd.Series or pd.DataFrame
        Validation target values.

    cat_features : list
        List of categorical feature column names or indices.

    params : dict
        Dictionary of additional CatBoost hyperparameters.

    Returns:
    --------
    CatBoostClassifier
        Trained CatBoost model.
    """
    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    valid_pool = Pool(X_valid, y_valid, cat_features=cat_features)

    model = CatBoostClassifier(
        random_seed=42,
        loss_function=BalancedLoglossObjective(),
        eval_metric='Logloss',
        **params
    )

    model.fit(train_pool, eval_set=valid_pool, early_stopping_rounds=50, verbose=112)

    return model