import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_data():
    print("Loading data...")
    train_txn = pd.read_csv('data/train_transaction.csv')
    train_id  = pd.read_csv('data/train_identity.csv')
    df = train_txn.merge(train_id, on='TransactionID', how='left')
    print(f"Data loaded: {df.shape}")
    return df

def create_features(df):
    print("Creating features...")

    df['transaction_hour'] = (df['TransactionDT'] // 3600) % 24
    df['transaction_day']  = (df['TransactionDT'] // 86400) % 7
    df['is_weekend']       = (df['transaction_day'] >= 5).astype(int)
    df['is_night']         = ((df['transaction_hour'] < 6) |
                               (df['transaction_hour'] > 22)).astype(int)

    df['amt_log']     = np.log1p(df['TransactionAmt'])
    df['amt_decimal'] = df['TransactionAmt'] - df['TransactionAmt'].astype(int)

    for col in ['card1', 'card4', 'card6']:
        grp = df.groupby(col)['TransactionAmt']
        df[f'{col}_mean_amt']  = df[col].map(grp.mean())
        df[f'{col}_std_amt']   = df[col].map(grp.std()).fillna(0)
        df[f'{col}_txn_count'] = df[col].map(grp.count())

    df['amt_to_card1_mean'] = df['TransactionAmt'] / (df['card1_mean_amt'] + 1)
    df = df.sort_values('TransactionDT')
    df['card1_velocity'] = df.groupby('card1').cumcount()

    if 'P_emaildomain' in df.columns:
        df['email_domain_fraud_risk'] = df['P_emaildomain'].map(
            df.groupby('P_emaildomain')['isFraud'].mean()
        ).fillna(0)

    if 'addr1' in df.columns and 'addr2' in df.columns:
        df['addr_match'] = (df['addr1'] == df['addr2']).astype(int)

    print(f"Features created. Shape: {df.shape}")
    return df

def select_and_encode(df):
    print("Encoding features...")

    missing_pct = df.isnull().sum() / len(df)
    drop_cols = missing_pct[missing_pct > 0.5].index.tolist()
    drop_cols += ['TransactionID', 'TransactionDT']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    if 'isFraud' in df.columns:
        y = df['isFraud'].copy()
        X = df.drop(columns=['isFraud'])
    else:
        y = None
        X = df.copy()

    cat_cols = X.select_dtypes(include='object').columns.tolist()
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = X[col].astype(str)
        X[col] = le.fit_transform(X[col])
        le_dict[col] = le

    X = X.fillna(-999)

    print(f"Final feature shape: {X.shape}")
    return X, y, le_dict

if __name__ == '__main__':
    df = load_data()
    df = create_features(df)
    X, y, le_dict = select_and_encode(df)

    X.to_csv('data/X_features.csv', index=False)
    y.to_csv('data/y_labels.csv', index=False)
    joblib.dump(le_dict, 'model/label_encoders.pkl')

    print("\nFeatures saved successfully!")
    print(f"Total features: {X.shape[1]}")
    print(f"Total rows: {X.shape[0]}")