import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("Loading data...")
train_txn = pd.read_csv('data/train_transaction.csv')
train_id  = pd.read_csv('data/train_identity.csv')

df = train_txn.merge(train_id, on='TransactionID', how='left')
print(f"Total rows: {len(df)}")
print(f"Total columns: {df.shape[1]}")

fraud_count = df['isFraud'].value_counts()
print(f"\nFraud cases: {fraud_count[1]} ({fraud_count[1]/len(df)*100:.2f}%)")
print(f"Legit cases: {fraud_count[0]} ({fraud_count[0]/len(df)*100:.2f}%)")

missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).sort_values(ascending=False)
print("\nTop 10 columns with most missing values:")
print(missing_pct.head(10))

print(f"\nTransaction Amount Stats:")
print(df['TransactionAmt'].describe())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].bar(['Legit', 'Fraud'], fraud_count.values, color=['#378ADD', '#E24B4A'])
axes[0].set_title('Fraud vs Legit Transactions')
axes[0].set_ylabel('Count')

df[df['isFraud']==0]['TransactionAmt'].hist(
    bins=50, ax=axes[1], alpha=0.6, label='Legit', color='#378ADD')
df[df['isFraud']==1]['TransactionAmt'].hist(
    bins=50, ax=axes[1], alpha=0.6, label='Fraud', color='#E24B4A')
axes[1].set_title('Transaction Amount Distribution')
axes[1].set_xlabel('Amount')
axes[1].legend()
axes[1].set_xlim(0, 1000)

plt.tight_layout()
plt.savefig('logs/eda_plots.png', dpi=150)
plt.show()
print("\nEDA complete! Plot saved in logs/")