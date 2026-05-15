import os
import psycopg2
from sqlalchemy import create_engine
from dotenv import load_dotenv

load_dotenv()

def get_connection():
    conn = psycopg2.connect(
        host=os.getenv('DB_HOST', 'localhost'),
        port=os.getenv('DB_PORT', 5432),
        dbname=os.getenv('DB_NAME', 'frauddb'),
        user=os.getenv('DB_USER', 'postgres'),
        password=os.getenv('DB_PASS', 'Aryan@2003')
    )
    return conn

def get_engine():
    url = (f"postgresql://{os.getenv('DB_USER')}:{os.getenv('DB_PASS')}"
           f"@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}")
    return create_engine(url)

def insert_transaction(txn: dict):
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute("""
        INSERT INTO transactions
            (transaction_id, transaction_dt, amount, product_cd, card1,
             card4, card6, p_emaildomain, addr1, is_fraud, fraud_prob,
             fraud_flag, top_shap_feature, hour_of_day, day_of_week)
        VALUES
            (%(transaction_id)s, %(transaction_dt)s, %(amount)s,
             %(product_cd)s, %(card1)s, %(card4)s, %(card6)s,
             %(p_emaildomain)s, %(addr1)s, %(is_fraud)s, %(fraud_prob)s,
             %(fraud_flag)s, %(top_shap_feature)s,
             %(hour_of_day)s, %(day_of_week)s)
        ON CONFLICT (transaction_id) DO NOTHING;
    """, txn)
    conn.commit()
    cur.close()
    conn.close()

if __name__ == '__main__':
    try:
        conn = get_connection()
        print("Database connection successful!")
        conn.close()
    except Exception as e:
        print(f"Connection failed: {e}")