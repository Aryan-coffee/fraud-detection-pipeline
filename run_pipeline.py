import pandas as pd
import numpy as np
import joblib
import sys
import os
import warnings
warnings.filterwarnings('ignore')
sys.path.append('.')
from db.db_connect import insert_transaction, get_connection
from datetime import datetime
import time

print("="*50)
print("  FRAUD DETECTION PIPELINE STARTING...")
print("="*50)

# Model load karo
print("\nLoading model...")
model        = joblib.load('model/xgb_fraud_model.pkl')
config       = joblib.load('model/model_config.pkl')
le_dict      = joblib.load('model/label_encoders.pkl')
THRESHOLD    = config['threshold']
FEATURE_COLS = config['feature_names']
print(f"Model loaded! Threshold: {THRESHOLD:.2f}")

# Data load karo
print("\nLoading transaction data...")
train_txn = pd.read_csv('data/train_transaction.csv')
train_id  = pd.read_csv('data/train_identity.csv')
df = train_txn.merge(train_id, on='TransactionID', how='left')
print(f"Total transactions: {len(df)}")

def create_features(row):
    dt  = row.get('TransactionDT', 0) or 0
    amt = row.get('TransactionAmt', 0) or 0

    features = {
        'transaction_hour':       (dt // 3600) % 24,
        'transaction_day':        (dt // 86400) % 7,
        'is_weekend':             int(((dt // 86400) % 7) >= 5),
        'is_night':               int((dt // 3600) % 24 < 6 or
                                      (dt // 3600) % 24 > 22),
        'amt_log':                np.log1p(amt),
        'amt_decimal':            amt - int(amt),
        'card1_mean_amt':         amt,
        'card1_std_amt':          0,
        'card1_txn_count':        1,
        'card4_mean_amt':         amt,
        'card4_std_amt':          0,
        'card4_txn_count':        1,
        'card6_mean_amt':         amt,
        'card6_std_amt':          0,
        'card6_txn_count':        1,
        'amt_to_card1_mean':      1.0,
        'card1_velocity':         0,
        'email_domain_fraud_risk':0,
        'addr_match':             0,
    }
    return features

def preprocess_row(row):
    raw      = row.to_dict()
    extra    = create_features(raw)
    combined = {**raw, **extra}
    df_row   = pd.DataFrame([combined])

    cat_cols = df_row.select_dtypes(include='object').columns
    for col in cat_cols:
        df_row[col] = df_row[col].astype(str)
        if col in le_dict:
            try:
                df_row[col] = le_dict[col].transform(df_row[col])
            except ValueError:
                df_row[col] = -1
        else:
            df_row[col] = -1

    for col in FEATURE_COLS:
        if col not in df_row.columns:
            df_row[col] = -999

    df_row = df_row[FEATURE_COLS].fillna(-999)
    return df_row

def get_fraud_flag(prob):
    if prob >= 0.70:
        return 'HIGH'
    elif prob >= 0.40:
        return 'MEDIUM'
    else:
        return 'LOW'

# Pipeline run karo
print("\nProcessing transactions...")
print("-"*50)

processed = 0
fraud_found = 0
errors = 0
LIMIT = 5000  # pehle 5000 transactions

for idx, row in df.head(LIMIT).iterrows():
    try:
        X_row    = preprocess_row(row)
        prob     = float(model.predict_proba(X_row)[0][1])
        is_fraud = prob >= THRESHOLD
        flag     = get_fraud_flag(prob)

        dt = row.get('TransactionDT', 0) or 0
        txn_record = {
            'transaction_id':   int(row.get('TransactionID', 0)),
            'transaction_dt':   datetime.fromtimestamp(min(int(dt), 2**31-1)),
            'amount':           float(row.get('TransactionAmt', 0) or 0),
            'product_cd':       str(row.get('ProductCD', '') or ''),
            'card1':            str(row.get('card1', '') or ''),
            'card4':            str(row.get('card4', '') or ''),
            'card6':            str(row.get('card6', '') or ''),
            'p_emaildomain':    str(row.get('P_emaildomain', '') or ''),
            'addr1':            str(row.get('addr1', '') or ''),
            'is_fraud':         bool(is_fraud),
            'fraud_prob':       round(prob, 4),
            'fraud_flag':       flag,
            'top_shap_feature': 'n/a',
            'hour_of_day':      int((dt // 3600) % 24),
            'day_of_week':      int((dt // 86400) % 7),
        }

        insert_transaction(txn_record)
        processed += 1

        if is_fraud:
            fraud_found += 1

        if flag == 'HIGH':
            print(f"[ALERT] TxnID={row.get('TransactionID')} "
                  f"Prob={prob:.3f} "
                  f"Amt=${row.get('TransactionAmt',0):.2f} "
                  f"Flag=HIGH")

        if processed % 500 == 0:
            print(f"Processed: {processed}/{LIMIT} | "
                  f"Fraud found: {fraud_found} | "
                  f"Errors: {errors}")

    except Exception as e:
        errors += 1
        continue

print("\n" + "="*50)
print("  PIPELINE COMPLETE!")
print("="*50)
print(f"Total processed:  {processed}")
print(f"Fraud detected:   {fraud_found}")
print(f"Fraud rate:       {fraud_found/processed*100:.2f}%")
print(f"Errors:           {errors}")
print("\nData successfully inserted in PostgreSQL!")
print("Now open Power BI and connect to frauddb database!")