# Data

The four datasets below are available in prepared form as assets of the
[data release](../../../releases/tag/data-v1). Each archive holds the arrays the training scripts read: transactions
in time order with attributes, labels and split (`tx/`), the message-passing graphs, the node profiles and a
description (`info.json`). Unpack them into `cache/j45/`.

| Archive | Derived from | Source | Licence |
|---|---|---|---|
| `HI-Small.zip`, `LI-Small.zip` | IBM Transactions for Anti Money Laundering (AMLworld), E. Altman et al. | https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml | [CDLA-Sharing-1.0](https://cdla.io/sharing-1-0/); the archives are shared under the same agreement |
| `TabFormer-1-graphs-train.zip` to `TabFormer-4-test.zip` (all four are needed) | IBM TabFormer credit-card transactions, I. Padhi et al. | https://github.com/IBM/TabFormer | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0); modified: features, graphs and profiles were computed from the original file |
| `Control.zip` | Financial Transactions Dataset for Fraud Detection, A. Kumar | https://www.kaggle.com/datasets/aryan208/financial-transactions-dataset-for-fraud-detection | [CC0](https://creativecommons.org/publicdomain/zero/1.0/) |

The Elliptic dataset is licensed under CC BY-NC-ND 4.0, which does not allow derived versions to be shared. Download
it from https://www.kaggle.com/datasets/ellipticco/elliptic-data-set, put its three CSV files into
`data/elliptic_bitcoin_dataset/` and run `python bundles.py Elliptic`.

The histories on Elliptic need the Bitcoin addresses of the transactions, which the Elliptic++ dataset (Y. Elmougy and
L. Liu, KDD 2023) adds. Download `AddrTx_edgelist.csv` and `TxAddr_edgelist.csv` through
https://github.com/git-disl/EllipticPlusPlus and put them into `data/elliptic_plus_plus/`. The files are not part of the
release, because their source states no licence.

To prepare the other datasets from the original files instead, place them here (or point `FCE_DATA` to their folder):

    IBM_Transactions_AML/HI-Small_Trans.csv, HI-Small_accounts.csv, LI-Small_Trans.csv, LI-Small_accounts.csv
    credit_card_transactions-ibm_v2.csv
    financial_fraud_detection_dataset.csv
