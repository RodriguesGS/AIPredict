import logging
import pandas as pd

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder


def evaluate(y_test: list, y_pred: list, label_encoder: LabelEncoder,) -> dict:

    logging.info('Results:\n')
    
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=label_encoder.classes_,)

    print(f"{'─' * 20}")
    print(f'Accuracy: {acc:.4f}')
    print(f"{'─' * 20}")
    print('\nConfusion Matrix:')
    print(cm)
    print(f'\nClassification Report:')
    print(report)

    return {'accuracy': acc, 'confusion_matrix': cm, 'report': report}


def show_sample_predictions(X_test: pd.DataFrame, y_test: list, y_pred: list, label_encoder: LabelEncoder):
    
    logging.info('Sample Predictions')

    preview_df = X_test.head(10).copy()
    preview_df['real_class'] = label_encoder.inverse_transform(y_test[:10])
    preview_df['predicted_class'] = label_encoder.inverse_transform(y_pred[:10])

    print(preview_df)
    