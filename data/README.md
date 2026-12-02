# Data

The data belong to the organizers of the ENPC × eleven hackathon. **They are not distributed in this repository.**
To rerun the code, place these files in this folder:

| File | Rows | Columns |
|---|---:|---|
| `transactions.csv` (or `transactions_part0.csv` … `transactions_part14.csv`) | 1,176,597 | ClientID, ProductID, SaleTransactionDate, StoreID, Quantity, SalesNetAmountEuro |
| `clients.csv` | 424,037 | ClientID, ClientSegment, ClientCountry, ClientOptINEmail, ClientOptINPhone, ClientGender, Age |
| `products.csv` | 47,458 | ProductID, Category, FamilyLevel1, FamilyLevel2, Universe |
| `stocks.csv` | 16,024 | StoreCountry, ProductID, Quantity |
| `stores.csv` | 606 | StoreID, StoreCountry |
| `test_clients_validation.csv`, `test_clients_final.csv` | 300 / 200 | ClientID |
| `submission_template.csv` | 500 | ClientID, item_1 … item_5, KEY |

Transactions run from 2023-01-01 to 2025-02-15, across 7 countries and 151 stores. They cover sports products:
cycling, football, rugby, handball, badminton, etc.
