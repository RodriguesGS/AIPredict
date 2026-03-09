import logging
import pandas as pd

from src.config import CATEGORICAL_FEATURES, KNN_NEIGHBORS, KNN_WEIGHTS, NUMERIC_FEATURES

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tqdm import tqdm

def build_pipeline() -> Pipeline:

    logging.info('Preprocessing pipeline...')
    
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])
    
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("knn", KNeighborsClassifier(
            n_neighbors=KNN_NEIGHBORS,
            weights=KNN_WEIGHTS,
        )),
    ])

    logging.info('Preprocessing pipeline created 😉\n')

    return model

def train_model(model: Pipeline, X_train: pd.DataFrame, y_train: list) -> Pipeline:
    
    logging.info( 'Starting training...')
    
    model.fit(X_train, y_train)

    logging.info('Model training completed 😉\n')

    return model


def predict(model: Pipeline, X_test: pd.DataFrame, batch_size: int = 50) -> list:

    logging.info('Making Predictions...\n')

    all_preds = []
    batches = range(0, len(X_test), batch_size)

    for i in tqdm(batches, desc="Batch Predictions", unit="batch"):
        batch = X_test.iloc[i: i + batch_size]
        preds = model.predict(batch)
        all_preds.extend(preds)

    logging.info('Predictions generated successfully 😉\n')

    return all_preds