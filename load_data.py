import pandas as pd
import numpy as np
import joblib
from db.db_connect import insert_transaction
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("Loading model...")
model = joblib.load('model/xgb_fraud_model.pkl')
config = joblib.load('model/model_config.pkl')
le_dict = joblib.load('model/label_encoders.pkl')
THRESHOLD = config['threshold']
FEATURE_COLS = config['feature_names']

print("Loading data...")
df = pd.read_csv('data/train_transaction.csv')
df = df.head(10000)
print(f"Processing {len(df)} transactions...")

success = 0
errors = 0

for idx, row in df.iterrows():
    try:
        dt = row.get('TransactionDT', 0)
        amt = row.get('TransactionAmt', 0) or 0
        features = {}
        for col in FEATURE_COLS:
            if col in row.index:
                val = row[col]
                if pd.isna(val):
                    features[col] = -999
                else:
                    features[col] = val
            else:
                features[col] = -999
        X_row = pd.DataFrame([features])
        cat_cols = X_row.select_dtypes(include='object').columns
        for col in cat_cols:
            X_row[col] = X_row[col].astype(str)
            if col in le_dict:
                try:
                    X_row[col] = le_dict[col].transform(X_row[col])
                except ValueError:
                    X_row[col] = -1
            else:
                X_row[col] = -1
        X_row = X_row[FEATURE_COLS].fillna(-999)
        prob = float(model.predict_proba(X_row)[0][1])
        if prob >= 0.70:
            flag = 'HIGH'
        elif prob >= 0.40:
            flag = 'MEDIUM'
        else:
            flag = 'LOW'
        txn = {
            'transaction_id': int(row['TransactionID']),
            'transaction_dt': datetime.fromtimestamp(min(int(dt), 2**31-1)),
            'amount': float(amt),
            'product_cd': str(row.get('ProductCD', '')),
            'card1': str(row.get('card1', '')),
            'card4': str(row.get('card4', '')),
            'card6': str(row.get('card6', '')),
            'p_emaildomain': str(row.get('P_emaildomain', '')),
            'addr1': str(row.get('addr1', '')),
            'is_fraud': bool(prob >= THRESHOLD),
            'fraud_prob': round(prob, 4),
            'fraud_flag': flag,
            'top_shap_feature': 'V69',
            'hour_of_day': (int(dt) // 3600) % 24,
            'day_of_week': (int(dt) // 86400) % 7,
        }
        insert_transaction(txn)
        success += 1
        if success % 500 == 0:
            print(f"Inserted {success} transactions...")
    except Exception as e:
        errors += 1
        if errors <= 3:
            print(f"Error: {e}")
        continue

print(f"\nDone!")
print(f"Success: {success}")
print(f"Errors:  {errors}")