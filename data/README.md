# Dataset Card — IEEE-CIS Fraud Detection

## Source

**IEEE-CIS Fraud Detection** (Kaggle competition, sponsored by IEEE Computational Intelligence Society).
- Kaggle: https://www.kaggle.com/competitions/ieee-fraud-detection
- IEEE DataPort mirror: https://ieee-dataport.org/documents/ieee-cis-fraud-detection (DOI: 10.21227/y5e7-wp63)
- License: Kaggle competition terms / IEEE DataPort (Creative Commons Attribution as mirrored). This prototype does not redistribute the dataset; you must download it yourself and place the CSVs under `data/raw/` (gitignored).

## Files

| File | Description |
|---|---|
| `train_transaction.csv` | Transaction-level training records (with `isFraud` target) |
| `train_identity.csv` | Identity-level records joined on `TransactionID` |
| `test_transaction.csv` | Held-out transaction records (target withheld) |
| `test_identity.csv` | Held-out identity records |
| `sample_submission.csv` | Example submission format |

## Schema

The two tables are joined on `TransactionID`. Not every transaction has a matching identity record, so a **left join** is used (missing identity fields stay NaN — no customer histories are invented).

Key columns:
- `TransactionID` — identifier (excluded from features; using it would encourage memorization/leakage)
- `TransactionDT` — timedelta from a reference datetime (**not** a real timestamp); used for the chronological split only
- `isFraud` — binary target (1 = fraud)
- Categorical: `ProductCD`, `card1`–`card6`, `addr1`, `addr2`, `P_emaildomain`, `R_emaildomain`, `M1`–`M9`, `id_12`–`id_38`, `DeviceType`, `DeviceInfo`
- Numeric: `TransactionAmt`, `V1`–`V339`, `D1`–`D15`, etc.

## Observed characteristics (train partition)

- Rows × columns: ~590,540 × 394 (transaction) ; ~144,233 × 41 (identity)
- Class balance: ~96.5% legitimate / ~3.5% fraud (severe imbalance)
- Identity coverage: ~24% of transactions have a matching identity record
- Missingness: heavy in several columns (e.g., `dist2`, `D6`–`D15`, `V*` >85% missing in some)
- Feature types: mostly float, some object/string categoricals

## Limitations (important)

1. **Imbalance:** accuracy is misleading — a trivial all-legit classifier scores ~96.5% accuracy while catching zero fraud. We report PR-AUC, ROC-AUC, precision, recall, F1, and false-positive rate instead.
2. **No real customer data:** `TransactionID` is a synthetic proxy identifier, not a real customer ID, card number, or merchant name. No payment authorization outcome is present beyond `isFraud`.
3. **Relative time:** `TransactionDT` is a timedelta, not a real timestamp; velocity features built on it are proxy-based and documented as such.
4. **Incomplete identity:** left-join means many transactions lack device/email identity; missingness is preserved, not imputed with invented values.
5. **Prototype only:** metrics are measured on this public dataset and do not imply real-world fraud-prevention performance.

## Usage

Extract the Kaggle zip so that `data/raw/` contains the four CSVs, then set `DATA_DIR` in `.env` and run `scripts/train.py` / `scripts/evaluate.py`. The test set is never touched during training.
