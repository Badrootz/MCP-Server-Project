import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from catboost import CatBoostClassifier

def train_random_forest(X_train, y_train, X_test, y_test, cat_features, models_dir):
    print("\n=== Training RandomForest ===")
    X_train_rf = X_train.copy()
    X_test_rf = X_test.copy()
    
    encoders = {}
    for col in cat_features:
        le = LabelEncoder()
        X_train_rf[col] = le.fit_transform(X_train_rf[col].astype(str))
        X_test_rf[col] = le.transform(X_test_rf[col].astype(str))
        encoders[col] = le
        
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf.fit(X_train_rf, y_train)
    
    y_pred = rf.predict(X_test_rf)
    print(classification_report(y_test, y_pred))
    
    joblib.dump(rf, os.path.join(models_dir, 'rf_model.joblib'))
    joblib.dump(encoders, os.path.join(models_dir, 'encoders.joblib'))
    return rf

def train_catboost(X_train, y_train, X_test, y_test, cat_features, models_dir):
    print("\n=== Training CatBoost ===")
    model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.1,
        depth=6,
        eval_metric='F1',
        random_seed=42,
        verbose=100,
        auto_class_weights='Balanced'
    )
    
    model.fit(
        X_train, y_train,
        cat_features=cat_features,
        eval_set=(X_test, y_test),
        early_stopping_rounds=50
    )
    
    model.save_model(os.path.join(models_dir, 'cb_model.cbm'))
    return model

if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    processed_dir = os.path.join(base_dir, 'data/processed')
    models_dir = os.path.join(base_dir, 'models')
    
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        
    # Incarcare date
    X_train = pd.read_csv(os.path.join(processed_dir, 'X_train.csv'))
    X_test = pd.read_csv(os.path.join(processed_dir, 'X_test.csv'))
    y_train = pd.read_csv(os.path.join(processed_dir, 'y_train.csv')).values.ravel()
    y_test = pd.read_csv(os.path.join(processed_dir, 'y_test.csv')).values.ravel()
    
    cat_features = ['state', 'area_code', 'international_plan', 'voice_mail_plan']
    
    train_random_forest(X_train, y_train, X_test, y_test, cat_features, models_dir)
    train_catboost(X_train, y_train, X_test, y_test, cat_features, models_dir)
