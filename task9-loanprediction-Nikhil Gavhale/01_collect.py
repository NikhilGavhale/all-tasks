# Step 1: Data collection - download the loan applications CSV and record its fingerprint
import hashlib
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/smit-V/Loan-Status-Prediction/main/train.csv"
DEST = Path("data/raw/loan_train.csv")
DEST.parent.mkdir(parents=True, exist_ok=True)

urllib.request.urlretrieve(URL, DEST)
digest = hashlib.sha256(DEST.read_bytes()).hexdigest()
print(f"Downloaded {DEST} ({DEST.stat().st_size:,} bytes)")
print(f"Source: {URL}")
print(f"SHA-256: {digest}")
