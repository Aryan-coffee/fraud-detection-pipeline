import pandas as pd
import json
import time
import os
from confluent_kafka import Producer
from dotenv import load_dotenv
load_dotenv()

BROKER = os.getenv('KAFKA_BROKER', 'localhost:9092')
TOPIC  = os.getenv('KAFKA_TOPIC', 'transactions')

conf = {'bootstrap.servers': BROKER}
producer = Producer(conf)

def delivery_report(err, msg):
    if err is not None:
        print(f'Error: {err}')

def stream_transactions(csv_path, delay=0.02, limit=None):
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    if limit:
        df = df.head(limit)

    print(f"Streaming {len(df)} transactions...")
    sent = 0

    for _, row in df.iterrows():
        txn = row.to_dict()
        txn = {k: (None if pd.isna(v) else v) for k, v in txn.items()}

        producer.produce(
            TOPIC,
            value=json.dumps(txn, default=str).encode('utf-8'),
            callback=delivery_report
        )
        sent += 1

        if sent % 500 == 0:
            producer.flush()
            print(f"Sent {sent} transactions...")

        time.sleep(delay)

    producer.flush()
    print(f"Done! Total sent: {sent}")

if __name__ == '__main__':
    stream_transactions(
        'data/train_transaction.csv',
        delay=0.02,
        limit=10000
    )