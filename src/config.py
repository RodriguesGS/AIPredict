import dotenv
import os

dotenv.load_dotenv()

SHEET_ID = os.getenv('SHEET_ID')
G_ID = os.getenv('G_ID')

DATA_URL = f'https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv&gid={G_ID}'

TARGET = 'backup_status'

CATEGORICAL_FEATURES = [
    'company_status',
    'sector',
    'company_size',
    'backup_platform',
    'data_criticality',
]

NUMERIC_FEATURES = [
    'total_files',
    'backups_last_30d',
    'backups_last_90d',
    'avg_gap_days_2y',
    'avg_gap_days_recent',
    'success_rate_30d',
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

KNN_NEIGHBORS = 5
KNN_WEIGHTS = 'distance'

TEST_SIZE = 0.2
RANDOM_STATE = 42