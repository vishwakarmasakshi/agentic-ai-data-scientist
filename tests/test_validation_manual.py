import pandas as pd
from core.data_validator import validate_data

df = pd.DataFrame({
    "Age": [25, 30, None, 25, 40],
    "Salary": [50000, None, 60000, 50000, 80000],
    "Country": ["India"] * 5,
    "Empty": [None] * 5
})

report = validate_data(df)

print("Dataset:")
print(df)

print("\nTotal Missing:", report["total_missing"])
print("Duplicate Rows:", report["duplicate_rows"])
print("Constant Columns:", report["constant_columns"])
print("Empty Columns:", report["empty_columns"])