import pandas as pd
import numpy as np
import logging

from src.config import DATA_URL, TARGET, FEATURES, TEST_SIZE, RANDOM_STATE

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

def load_data() -> pd.DataFrame:
    
    logging.info('Loading Data...')
    
    df = pd.read_csv(DATA_URL)
    
    logging.info(f'Dataset Shape: {df.shape}')
    print('\nPreview:')
    print(df.head())
    logging.info('Dataset loaded successfully 😉\n')
    
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    
    logging.info('Cleaning Data...')

    for col in ['snapshot_date', 'last_backup_at']:
        df[col] = pd.to_datetime(df[col], errors='coerce')

    df[TARGET] = df[TARGET].astype(str).str.strip().str.lower()
    df = df.dropna(subset=FEATURES + [TARGET]).copy()

    print(f'\nTarget Distribution:\n{df[TARGET].value_counts()}')
    logging.info('Data cleaned and target normalized 😉\n')

    return df

def prepare_features(df: pd.DataFrame)-> tuple[pd.DataFrame, np.ndarray, LabelEncoder]:

    logging.info('Preparing features and target...')

    X = df[FEATURES]
    y_raw = df[TARGET]

    label_encoder = LabelEncoder()
    y = np.asarray(label_encoder.fit_transform(y_raw))

    logging.info(f'Classes: {list(label_encoder.classes_)}')
    logging.info(f'Features — Categorical: {len([c for c in FEATURES if c in df.select_dtypes(include='object').columns])} | Numeric: {len([c for c in FEATURES if c not in df.select_dtypes(include='object').columns])}')
    logging.info('Features and target prepared 😉\n')

    return X, y, label_encoder

def split_data(X: pd.DataFrame, y: np.ndarray) -> tuple:

    logging.info(f'Training/Test Split...')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f'Train Shape: {X_train.shape}')
    print(f'Test Shape: {X_test.shape}')
    
    logging.info('Train/test split completed 😉\n')

    return X_train, X_test, y_train, y_test