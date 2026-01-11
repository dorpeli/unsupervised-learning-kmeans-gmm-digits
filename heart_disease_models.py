# prompt to claude: https://claude.ai/share/aea39695-f1c7-443b-bf27-011a15f43964

import pandas as pd
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.base import BaseEstimator
from typing import Tuple


# ============================================
# Base Decision Tree Implementation
# ============================================

class BaseDecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1):
        """
        Initialize the base decision tree with optional parameters for maximum depth,
        minimum samples required to split, and minimum samples required at a leaf node.
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.tree = None

    def _entropy(self, y):
        """Calculate entropy for a set of labels"""
        if len(y) == 0:
            return 0
        counts = Counter(y)
        probabilities = [count / len(y) for count in counts.values()]
        entropy = 0
        for p in probabilities:
            if p > 0:
                entropy -= p * np.log2(p)
        return entropy

    def _information_gain(self, X, y, feature_idx, threshold):
        """Calculate Information Gain for a split"""
        parent_entropy = self._entropy(y)
        left_mask = X[:, feature_idx] <= threshold
        right_mask = ~left_mask
        if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
            return 0
        n = len(y)
        n_left, n_right = np.sum(left_mask), np.sum(right_mask)
        left_entropy = self._entropy(y[left_mask])
        right_entropy = self._entropy(y[right_mask])
        weighted_entropy = (n_left / n) * left_entropy + (n_right / n) * right_entropy
        return parent_entropy - weighted_entropy

    def _build_tree(self, X, y, depth=0, feature_indices=None):
        """
        Recursively build the decision tree.
        Stopping conditions:
        - Reached max depth (if set)
        - Not enough samples to split
        - All samples have the same label (pure set)
        """
        if (self.max_depth is not None and depth >= self.max_depth) or \
                len(y) < self.min_samples_split or \
                len(np.unique(y)) == 1:
            return {"leaf": True, "class": Counter(y).most_common(1)[0][0]}

        feature, threshold, gain = self._find_best_split(X, y, feature_indices)

        if feature is None or gain == 0:
            return {"leaf": True, "class": Counter(y).most_common(1)[0][0]}

        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        if np.sum(left_mask) < self.min_samples_leaf or \
                np.sum(right_mask) < self.min_samples_leaf:
            return {"leaf": True, "class": Counter(y).most_common(1)[0][0]}

        # Recursively build left and right subtrees
        left_tree = self._build_tree(X[left_mask], y[left_mask], depth + 1, feature_indices)
        right_tree = self._build_tree(X[right_mask], y[right_mask], depth + 1, feature_indices)

        return {
            "leaf": False,
            "feature": feature,
            "threshold": threshold,
            "left": left_tree,
            "right": right_tree
        }


# ============================================
# Single Decision Tree Implementation
# ============================================

class SingleDecisionTree(BaseDecisionTree):
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1):
        """
        Initialize the custom decision tree with optional parameters for maximum depth,
        minimum samples required to split, and minimum samples required at a leaf node.
        """
        super().__init__(max_depth, min_samples_split, min_samples_leaf)

    def _find_best_split(self, X, y, feature_indices=None):
        """
        Find the best split for the data by maximizing information gain.
        Considers all features.
        """
        best_gain = 0
        best_feature = None
        best_threshold = None
        n_features = X.shape[1]
        for feature_idx in range(n_features):
            thresholds = np.unique(X[:, feature_idx])
            for threshold in thresholds:
                gain = self._information_gain(X, y, feature_idx, threshold)
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold
        return best_feature, best_threshold, best_gain

    def fit(self, X, y):
        """Train the model by building the tree based on the data"""
        self.tree = self._build_tree(X, y)
        return self

    def _predict_single(self, x, tree):
        """Predict the class for a single sample by traversing the tree"""
        if tree["leaf"]:
            return tree["class"]
        if x[tree["feature"]] <= tree["threshold"]:
            return self._predict_single(x, tree["left"])
        else:
            return self._predict_single(x, tree["right"])

    def predict(self, X):
        """Predict the class for multiple samples"""
        return np.array([self._predict_single(x, self.tree) for x in X])


# ============================================
# Random Forest Implementation
# ============================================

class CustomRandomForest(BaseDecisionTree):
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features='sqrt', bootstrap=True, random_state=None):
        """
        Initialize the custom random forest with parameters for number of trees, tree depth,
        minimum samples for split/leaf, feature selection, bootstrapping, and random state.
        """
        super().__init__(max_depth, min_samples_split, min_samples_leaf)
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.trees = []
        self.feature_indices = []

    def _bootstrap_sample(self, X, y, random_state):
        """Create a bootstrap sample (random sample with replacement)"""
        np.random.seed(random_state)
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        return X[indices], y[indices]

    def _get_feature_indices(self, n_features, random_state):
        """Select a random subset of features for splitting (feature bagging)"""
        np.random.seed(random_state)
        if self.max_features == 'sqrt':
            n_features_to_select = int(np.sqrt(n_features))
        elif self.max_features == 'log2':
            n_features_to_select = int(np.log2(n_features))
        elif isinstance(self.max_features, int):
            n_features_to_select = self.max_features
        elif isinstance(self.max_features, float):
            n_features_to_select = int(self.max_features * n_features)
        else:
            n_features_to_select = n_features
        return np.random.choice(n_features, size=n_features_to_select, replace=False)

    def _find_best_split(self, X, y, feature_indices=None):
        """
        Find the best split among the selected features (feature_indices).
        """
        best_gain = 0
        best_feature = None
        best_threshold = None
        if feature_indices is None:
            feature_indices = range(X.shape[1])
        for feature_idx in feature_indices:
            thresholds = np.unique(X[:, feature_idx])
            for threshold in thresholds:
                gain = self._information_gain(X, y, feature_idx, threshold)
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold
        return best_feature, best_threshold, best_gain

    def fit(self, X, y):
        """Train the random forest by building multiple trees on bootstrap samples"""
        if self.random_state is not None:
            np.random.seed(self.random_state)
        self.trees = []
        self.feature_indices = []
        for i in range(self.n_estimators):
            if self.bootstrap:
                X_bootstrap, y_bootstrap = self._bootstrap_sample(X, y,
                                                                  self.random_state + i if self.random_state else None)
            else:
                X_bootstrap, y_bootstrap = X, y
            feature_indices = self._get_feature_indices(X.shape[1],
                                                        self.random_state + i if self.random_state else None)
            tree = self._build_tree(X_bootstrap, y_bootstrap, depth=0, feature_indices=feature_indices)
            self.trees.append(tree)
            self.feature_indices.append(feature_indices)
        return self

    def _predict_single_tree(self, x, tree):
        """Predict the class for a single sample using one tree"""
        if tree["leaf"]:
            return tree["class"]
        if x[tree["feature"]] <= tree["threshold"]:
            return self._predict_single_tree(x, tree["left"])
        else:
            return self._predict_single_tree(x, tree["right"])

    def predict(self, X):
        """Predict the class for all samples by majority vote from all trees"""
        predictions = []
        for x in X:
            tree_predictions = []
            for tree in self.trees:
                pred = self._predict_single_tree(x, tree)
                tree_predictions.append(pred)
            final_prediction = Counter(tree_predictions).most_common(1)[0][0]
            predictions.append(final_prediction)
        return np.array(predictions)


# ============================================
# AdaBoost Implementation
# ============================================

class DecisionStump:
    """Decision Stump - a weak classifier (depth-1 decision tree)"""

    def __init__(self):
        """
        Initialize a decision stump with default parameters.
        """
        self.feature_idx = None
        self.threshold = None
        self.polarity = 1
        self.alpha = 0

    def fit(self, X, y, sample_weights):
        """
        Train the Decision Stump using weighted samples.
        Finds the best feature, threshold, and polarity to minimize weighted error.
        """
        n_samples, n_features = X.shape
        min_error = float('inf')

        for feature_idx in range(n_features):
            feature_values = np.unique(X[:, feature_idx])  # All unique values for this feature
            # Try every unique threshold for this feature
            for threshold in feature_values:
                # Try both polarities: 1 means <= threshold predicts -1, -1 means > threshold predicts -1
                for polarity in [1, -1]:
                    # Make predictions for all samples using this stump configuration
                    predictions = self._predict_stump(X, feature_idx, threshold, polarity)
                    # Compute the weighted error: sum of weights where prediction were wrong
                    error = np.sum(sample_weights * (predictions != y))

                    # If this configuration is better (lower error), save it
                    if error < min_error:
                        min_error = error
                        self.feature_idx = feature_idx
                        self.threshold = threshold
                        self.polarity = polarity

        # Compute the weight (alpha) for this stump in AdaBoost
        # If error is 0, set a large alpha (perfect classifier, avoid division by zero)

        if min_error == 0:
            self.alpha = 10
        else:
            # If the stump is very accurate (low error), its weight is high.
            # If the stump is barely better than random (error close to 0.5), its weight is low
            self.alpha = 0.5 * np.log((1 - min_error) / min_error)

        return min_error  # Return the minimum error found for this stump

    def _predict_stump(self, X, feature_idx, threshold, polarity):
        """Predict using the stump for all samples"""
        predictions = np.ones(X.shape[0])
        predictions[X[:, feature_idx] <= threshold] = -1

        if polarity == -1:
            predictions = -predictions

        return predictions

    def predict(self, X):
        """Predict using the trained stump"""
        return self._predict_stump(X, self.feature_idx, self.threshold, self.polarity)


class CustomAdaBoost:
    def __init__(self, n_estimators=50, random_state=None):
        """
        Initialize the custom AdaBoost classifier with number of estimators and random state.
        """
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.stumps = []
        self.stump_weights = []

    def fit(self, X, y):
        """
        Train AdaBoost using decision stumps as weak learners.
        Each stump is trained on a weighted sample distribution.
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)  # Ensure reproducibility

        # Convert labels to {-1, 1} for AdaBoost math
        y_encoded = np.where(y == 1, 1, -1)
        n_samples = X.shape[0]
        sample_weights = np.ones(n_samples) / n_samples  # Start with equal weights for all samples

        self.stumps = []
        self.stump_weights = []

        for i in range(self.n_estimators):
            stump = DecisionStump()
            # Train the stump using the current sample weights
            error = stump.fit(X, y_encoded, sample_weights)

            # If the error is too high, stop boosting (no better than random guessing)
            if error >= 0.5:
                # If this is the first stump, still add it (edge case)
                if len(self.stumps) == 0:
                    self.stumps.append(stump)
                    self.stump_weights.append(stump.alpha)
                break

            predictions = stump.predict(X)

            # Save the trained stump and its weight (alpha)
            self.stumps.append(stump)
            self.stump_weights.append(stump.alpha)

            # Update sample weights:
            # - Increase weights for misclassified samples (so next stump focuses on them)
            # - Decrease weights for correctly classified samples
            sample_weights = sample_weights * np.exp(-stump.alpha * y_encoded * predictions)
            sample_weights = sample_weights / np.sum(sample_weights)  # Normalize to sum to 1
            sample_weights = np.clip(sample_weights, 1e-10,
                                     1.0)  # Avoid issues by using a number close to zero instead of zero

        return self

    def predict(self, X):
        """
        Predict using the weighted majority vote of all stumps.
        """
        if not self.stumps:
            return np.zeros(X.shape[0])

        predictions = np.zeros(X.shape[0])

        for stump, weight in zip(self.stumps, self.stump_weights):
            predictions += weight * stump.predict(X)

        return np.where(predictions >= 0, 1, 0)
    # np.where explained - (condition, value_if_true, value_if_false), efficiently maps the score to the final class label


# ============================================
# Data Loading Functions
# ============================================

def load_and_clean_data(path: str) -> pd.DataFrame:
    """
    Load the dataset from the given path, assign column names, replace missing values,
    convert columns to numeric where needed, and binarize the target column.
    """
    df = pd.read_csv(path, names=[
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
    ])
    print(f"Dataset size: {df.shape[0]} rows, {df.shape[1]} columns")
    df.replace('?', np.nan, inplace=True)  # <-- Use np.nan instead of pd.NA
    df['ca'] = pd.to_numeric(df['ca'], errors='coerce')
    df['thal'] = pd.to_numeric(df['thal'], errors='coerce')
    df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)
    return df


def impute_and_split(df: pd.DataFrame):
    """
    Impute missing values in the features using the median strategy, then split the data
    into training and test sets with stratification on the target.
    median - the average of the two middle values in a the sorted array.
    """
    X = df.drop("target", axis=1)
    y = df["target"]
    X_imputed = SimpleImputer(strategy="median").fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y, test_size=0.2, random_state=42, stratify=y)
    return X_train, X_test, y_train.reset_index(drop=True), y_test.reset_index(drop=True)


def train_and_evaluate_model(model: BaseEstimator, X_train, X_test, y_train, y_test) -> Tuple[
    BaseEstimator, float, pd.DataFrame, list]:
    """
    Fit the given model on the training data, predict on the test data, and return the model,
    accuracy, classification report, and confusion matrix.
    """
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report_df = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).transpose()
    confusion = confusion_matrix(y_test, y_pred)
    return model, accuracy, report_df, confusion


# ============================================
# Sklearn implementations, for comparison
# ============================================

def build_sklearn_decision_tree(X_train, X_test, y_train, y_test):
    """
    Build and evaluate a scikit-learn DecisionTreeClassifier on the provided data.
    """
    dt = DecisionTreeClassifier(random_state=42)
    return train_and_evaluate_model(dt, X_train, X_test, y_train, y_test)


def build_sklearn_random_forest(X_train, X_test, y_train, y_test):
    """
    Build and evaluate a scikit-learn RandomForestClassifier on the provided data.
    """
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    return train_and_evaluate_model(rf, X_train, X_test, y_train, y_test)


def build_sklearn_adaboost(X_train, X_test, y_train, y_test):
    """
    Build and evaluate a scikit-learn AdaBoostClassifier on the provided data.
    """
    ada = AdaBoostClassifier(n_estimators=100, random_state=42)
    return train_and_evaluate_model(ada, X_train, X_test, y_train, y_test)


# ============================================
# Custom implementations
# ============================================

def build_single_decision_tree(X_train, X_test, y_train, y_test):
    """
    Build and evaluate the custom decision tree implementation on the provided data.
    """
    dt = SingleDecisionTree(max_depth=10, min_samples_split=5, min_samples_leaf=2)
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report_df = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).transpose()
    confusion = confusion_matrix(y_test, y_pred)

    return dt, accuracy, report_df, confusion


def build_custom_random_forest(X_train, X_test, y_train, y_test):
    """
    Build and evaluate the custom random forest implementation on the provided data.
    """
    rf = CustomRandomForest(n_estimators=100, max_depth=10, min_samples_split=5,
                            min_samples_leaf=2, max_features='sqrt', random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report_df = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).transpose()
    confusion = confusion_matrix(y_test, y_pred)

    return rf, accuracy, report_df, confusion


def build_custom_adaboost(X_train, X_test, y_train, y_test):
    """
    Build and evaluate the custom AdaBoost implementation on the provided data.
    """
    ada = CustomAdaBoost(n_estimators=100, random_state=42)
    ada.fit(X_train, y_train)
    y_pred = ada.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report_df = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).transpose()
    confusion = confusion_matrix(y_test, y_pred)

    return ada, accuracy, report_df, confusion


def print_results(name, acc, conf, report_df):
    """
    Print the accuracy, confusion matrix, and classification report for a model.
    """
    print(f"\n{name} Results:")
    print(f"Accuracy: {acc:.4f}")
    print("Confusion Matrix:")
    print(conf)
    # print("\nClassification Report:")
    # print(report_df.drop(["macro avg", "weighted avg"]))


def run_experiment(mode):
    """
    Run the full experiment pipeline for either 'sklearn' or 'custom' models, including loading data,
    splitting, training, and printing results for each model type.
    """
    df = load_and_clean_data("heart+disease/processed.cleveland.data")
    X_train, X_test, y_train, y_test = impute_and_split(df)

    if mode == 'sklearn':
        model_dt, acc_dt, report_dt_df, conf_dt = build_sklearn_decision_tree(X_train, X_test, y_train, y_test)
        model_rf, acc_rf, report_rf_df, conf_rf = build_sklearn_random_forest(X_train, X_test, y_train, y_test)
        model_ada, acc_ada, report_ada_df, conf_ada = build_sklearn_adaboost(X_train, X_test, y_train, y_test)
    elif mode == 'custom':
        model_dt, acc_dt, report_dt_df, conf_dt = build_single_decision_tree(X_train, X_test, y_train, y_test)
        model_rf, acc_rf, report_rf_df, conf_rf = build_custom_random_forest(X_train, X_test, y_train, y_test)
        model_ada, acc_ada, report_ada_df, conf_ada = build_custom_adaboost(X_train, X_test, y_train, y_test)
    else:
        raise ValueError("Unknown mode: {}. Use 'sklearn' or 'custom'.".format(mode))
    print(f"mode: '{mode}'")
    print_results("Decision Tree", acc_dt, conf_dt, report_dt_df)
    print_results("Random Forest", acc_rf, conf_rf, report_rf_df)
    print_results("AdaBoost", acc_ada, conf_ada, report_ada_df)


def cross_dataset_prediction(train_path, test_path, n_estimators=100, max_depth=10, min_samples_split=5,
                             min_samples_leaf=2, max_features='sqrt', random_state=42):
    """
    Train a CustomRandomForest on one dataset and evaluate it on another.
    Prints accuracy and confusion matrix if labels are available.
    """
    print(f"\n--- Cross-dataset prediction: Train on {train_path}, Predict on {test_path} ---")
    # 1. Train on train_path
    df_train = load_and_clean_data(train_path)
    X_train, X_test, y_train, y_test = impute_and_split(df_train)
    rf = CustomRandomForest(n_estimators=n_estimators, max_depth=max_depth, min_samples_split=min_samples_split,
                            min_samples_leaf=min_samples_leaf, max_features=max_features, random_state=random_state)
    rf.fit(X_train, y_train)

    # 2. Load and preprocess test_path data
    df_test = load_and_clean_data(test_path)
    X_test_all, _, y_test_all, _ = impute_and_split(df_test)  # Use all data for prediction

    # 3. Predict using the trained model
    y_pred_test = rf.predict(X_test_all)

    # 4. Evaluate if labels are available
    print(f"\nRandom Forest predictions on {test_path}:")
    if y_test_all is not None:
        acc_test = accuracy_score(y_test_all, y_pred_test)
        conf_test = confusion_matrix(y_test_all, y_pred_test)
        print(f"Accuracy: {acc_test:.4f}")
        print("Confusion Matrix:")
        print(conf_test)
    else:
        print("Predictions:", y_pred_test)


if __name__ == "__main__":
    # 'sklearn' or 'custom' for custom models
    run_experiment('sklearn')
    print("--------------------------------")
    run_experiment('custom')

    # Optional: Cross-dataset prediction example
    # (train on Cleveland dataset, predict on switzerland - to check for overfitting)

    # cross_dataset_prediction(
    #     train_path="heart+disease/processed.cleveland.data",
    #     test_path="heart+disease/processed.switzerland.data"
    # )