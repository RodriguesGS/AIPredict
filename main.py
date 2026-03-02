import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

SHEET_ID = '1XZHouIS8Sgj4JicE-YW3pE8CgSa9UlX5h0kkYi1lzkk'
GID = '79527494'
URL = f'https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv&gid={GID}'

FEATURES = [
    "company_status",
    "sector",
    "company_size",
    "backup_platform",
    "data_criticality",
    "total_files",
    "backups_last_30d",
    "backups_last_90d",
    "avg_gap_days_2y",
    "avg_gap_days_recent",
    "success_rate_30d",
]

TARGET = 'backup_status'

CATEGORICAL_FEATURES = [
    "company_status",
    "sector",
    "company_size",
    "backup_platform",
    "data_criticality",
]

NUMERIC_FEATURES = [
    "total_files",
    "backups_last_30d",
    "backups_last_90d",
    "avg_gap_days_2y",
    "avg_gap_days_recent",
    "success_rate_30d",
]

def section_name(title):
    return print(f'\n======= {title} =======\n')

def dist_classes(frame, target_col, title):
    vc = frame[target_col].value_counts(dropna=False)
    pct = (vc / len(frame) * 100).round(1)
    out = pd.DataFrame({'count': vc, '%': pct})
    print(f'\n- {title} (n={len(frame)})')
    print(out)

def main():
    section_name('Loading Data')
    df = pd.read_csv(URL)
    print(f'Dataset shape: {df.shape}')

    print('\nPreview:')
    print(df.head())
    print('Dataset loaded successfully')

    section_name('Cleaning Data')
    for col in ['snapshot_date', 'last_backup_at']:
        df[col] = pd.to_datetime(df[col], errors='coerce')
        
    df[TARGET] = df[TARGET].astype(str).str.strip().str.lower()
    df = df.dropna(subset=FEATURES + [TARGET]).copy()

    print('Target Distribution:')
    print(df[TARGET].value_counts())
    print('Data cleaned and target normalized')

    section_name("Preparing Data")
    X = df[FEATURES]
    y_raw = df[TARGET]

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    print(f'Categorical features({len(CATEGORICAL_FEATURES)}): {CATEGORICAL_FEATURES}')
    print(F'Numeric features({len(NUMERIC_FEATURES)}): {NUMERIC_FEATURES}')

    print('Classes', list(label_encoder.classes_))
    print('Features and target prepared')
    
    section_name('Training/Test Split')
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f'Train shape: {X_train.shape}')
    print(f'Test shape: {X_test.shape}')

    train_df = X_train.copy()
    train_df[TARGET] = label_encoder.inverse_transform(y_train)

    test_df = X_test.copy()
    test_df[TARGET] = label_encoder.inverse_transform(y_test)

    dist_classes(df, TARGET, 'Complete Dataset')
    dist_classes(train_df, TARGET, 'Train Dataset')
    dist_classes(test_df, TARGET, 'Test Dataset')

    print('Train/test split completed')
    
    section_name('PreProcessing Pipeline')
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES)
    ])
    print('Preprocessing pipeline created')
    
    section_name("Creating the Model")
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("knn", KNeighborsClassifier(
            n_neighbors=5,
            weights="distance"
        ))
    ])
    print('Model created successfully')
    
    section_name("Trainig Model")
    model.fit(X_train, y_train)
    print('Model training completed')
    
    section_name("Making Predictions")
    y_pred = model.predict(X_test)
    print('Predictions generated successfully')
    
    section_name("Results")
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=label_encoder.classes_)

    print("Accuracy", f"{acc:.4f}")

    print("\nConfusion Matrix")
    print(cm)

    print("\nClassification Report")
    print(report)

    section_name("Sample Predictions")
    preview_df = X_test.copy().head(10)
    preview_pred = y_pred[:10]
    preview_real = y_test[:10]

    preview_df["real_class"] = label_encoder.inverse_transform(preview_real)
    preview_df["predicted_class"] = label_encoder.inverse_transform(preview_pred)

    print(preview_df)
    print('\n😎😎 Execution completed successfully 😎😎')

if __name__ == "__main__":
    main()