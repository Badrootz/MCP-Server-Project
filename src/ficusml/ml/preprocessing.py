import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Elimina coloanele redundante si mapeaza variabila target.
    """
    df_clean = df.copy()
    
    # Eliminarea coloanelor redundante (corelate 100% cu minutele)
    cols_to_drop = ['total_day_charge', 'total_eve_charge', 'total_night_charge', 'total_intl_charge']
    df_clean = df_clean.drop(columns=[c for c in cols_to_drop if c in df_clean.columns])
    
    # Codificarea target-ului
    if 'payment_delay' in df_clean.columns:
        df_clean['payment_delay'] = df_clean['payment_delay'].map({'yes': 1, 'no': 0})
    
    return df_clean

def split_and_save_data(df: pd.DataFrame, target_col: str, test_size=0.3, base_path='.'):
    """
    Imparte datele in train/test si le salveaza in data/processed.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    processed_dir = os.path.join(base_path, 'data/processed')
    if not os.path.exists(processed_dir):
        os.makedirs(processed_dir)
        
    X_train.to_csv(os.path.join(processed_dir, 'X_train.csv'), index=False)
    X_test.to_csv(os.path.join(processed_dir, 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join(processed_dir, 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join(processed_dir, 'y_test.csv'), index=False)
    
    print(f"Datele procesate au fost salvate in {processed_dir}")
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Scriptul poate fi rulat direct pentru a procesa datele
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    raw_path = os.path.join(base_dir, 'data/raw/telecomunicatii.csv')
    
    if os.path.exists(raw_path):
        df = pd.read_csv(raw_path)
        df_clean = clean_data(df)
        split_and_save_data(df_clean, 'payment_delay', base_path=base_dir)
    else:
        print(f"Eroare: Nu s-a gasit fisierul la {raw_path}")
