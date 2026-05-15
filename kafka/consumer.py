import json
import os
import numpy as np
import pandas as pd
import joblib
import sys
sys.path.append('.')
from confluent_kafka import Consumer, KafkaException
from dotenv import load_dotenv
from db.db_connect import insert_transaction
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

load_dotenv()

BROKER = os.getenv('KAFKA_BROKER', 'localhost:9092')
TOPIC  = os.getenv('KAFKA_TOPIC', 'transactions')

print("Loading model...")
model        = joblib.load('model/xgb_fraud_model.pkl')
config       = joblib.load('model/model_config.pkl')
le_dict      = joblib.load('model/label_encoders.pkl')
THRESHOLD    = config['threshold']
FEATURE_COLS = config['feature_names']
print(f"Model loaded. Threshold: {THRESHOLD:.2f}")

def preprocess_transaction(raw):
    df = pd.DataFrame([raw])

    dt = raw.get('TransactionDT', 0) or 0
    df['transaction_hour'] = (dt // 3600) % 24
    df['transaction_day']  = (dt // 86400) % 7
    df['is_weekend']       = int(df['transaction_day'].iloc[0] >= 5)
    df['is_night']         = int(
        df['transaction_hour'].iloc[0] < 6 or
        df['transaction_hour'].iloc[0] > 22
    )

    amt = raw.get('TransactionAmt', 0) or 0
    df['amt_log']     = np.log1p(amt)
    df['amt_decimal'] = amt - int(amt)

    for col in ['card1', 'card4', 'card6']:
        df[f'{col}_mean_amt']  = amt
        df[f'{col}_std_amt']   = 0
        df[f'{col}_txn_count'] = 1

    df['amt_to_card1_mean']       = 1.0
    df['card1_velocity']          = 0
    df['email_domain_fraud_risk'] = 0
    df['addr_match']              = 0

    cat_cols = df.select_dtypes(include='object').columns
    for col in cat_cols:
        df[col] = df[col].astype(str)
        if col in le_dict:
            try:
                df[col] = le_dict[col].transform(df[col])
            except ValueError:
                df[col] = -1
        else:
            df[col] = -1

    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = -999
    df = df[FEATURE_COLS].fillna(-999)
    return df

def get_fraud_flag(prob):
    if prob >= 0.70:
        return 'HIGH'
    elif prob >= 0.40:
        return 'MEDIUM'
    else:
        return 'LOW'

def run_consumer():
    conf = {
        'bootstrap.servers': BROKER,
        'group.id':          'fraud-ml-group',
        'auto.offset.reset': 'earliest'
    }
    consumer = Consumer(conf)
    consumer.subscribe([TOPIC])

    print(f"Consumer started. Listening on '{TOPIC}'...")
    processed = 0

    try:
        while True:
            msg = consumer.poll(timeout=1.0)
            if msg is None:
                continue
            if msg.error():
                print(f"Error: {msg.error()}")
                continue

            raw = json.loads(msg.value().decode('utf-8'))

            try:
                X_row    = preprocess_transaction(raw)
                prob     = float(model.predict_proba(X_row)[0][1])
                is_fraud = prob >= THRESHOLD
                flag     = get_fraud_flag(prob)
                top_feat = 'n/a'

                dt = raw.get('TransactionDT', 0) or 0
                txn_record = {
                    'transaction_id':   raw.get('TransactionID'),
                    'transaction_dt':   datetime.fromtimestamp(min(dt, 2**31-1)),
                    'amount':           raw.get('TransactionAmt', 0),
                    'product_cd':       str(raw.get('ProductCD', '')),
                    'card1':            str(raw.get('card1', '')),
                    'card4':            str(raw.get('card4', '')),
                    'card6':            str(raw.get('card6', '')),
                    'p_emaildomain':    str(raw.get('P_emaildomain', '')),
                    'addr1':            str(raw.get('addr1', '')),
                    'is_fraud':         is_fraud,
                    'fraud_prob':       round(prob, 4),
                    'fraud_flag':       flag,
                    'top_shap_feature': top_feat,
                    'hour_of_day':      (dt // 3600) % 24,
                    'day_of_week':      (dt // 86400) % 7,
                }

                insert_transaction(txn_record)
                processed += 1

                if flag == 'HIGH':
                    print(f"[ALERT] TxnID={raw.get('TransactionID')} "
                          f"Prob={prob:.3f} Amt=${raw.get('TransactionAmt',0):.2f}")
                elif processed % 100 == 0:
                    print(f"Processed {processed} transactions...")

            except Exception as e:
                print(f"Error: {e}")
                continue

    except KeyboardInterrupt:
        pass
    finally:
        consumer.close()

if __name__ == '__main__':
    run_consumer()