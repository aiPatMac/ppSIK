import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score


def train_models(X, y, test_size=0.3, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=1000, random_state=random_state)
    lr.fit(X_train_scaled, y_train)

    rf = RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
    rf.fit(X_train, y_train)

    return {
        'scaler': scaler,
        'lr': lr,
        'rf': rf,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'X_train_scaled': X_train_scaled,
        'X_test_scaled': X_test_scaled
    }


def evaluate_models(models):
    lr = models['lr']
    rf = models['rf']
    X_test = models['X_test']
    X_test_scaled = models['X_test_scaled']
    y_test = models['y_test']

    y_prob_lr = lr.predict_proba(X_test_scaled)[:, 1]
    y_prob_rf = rf.predict_proba(X_test)[:, 1]

    auc_lr = roc_auc_score(y_test, y_prob_lr)
    auc_rf = roc_auc_score(y_test, y_prob_rf)

    return {
        'auc_lr': float(auc_lr),
        'auc_rf': float(auc_rf),
        'y_prob_lr': y_prob_lr,
        'y_prob_rf': y_prob_rf,
        'y_test': y_test
    }
