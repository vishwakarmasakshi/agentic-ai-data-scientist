from core.data_loader import (
    load_csv,
    load_excel,
    load_mysql
)

from getpass import getpass


csv_df = load_csv("data/Churn_Modelling.csv")

print("CSV loaded successfully!")
print("CSV Shape:", csv_df.shape)


excel_df = load_excel("data/sample_customers.xlsx")

print("\nExcel loaded successfully!")
print("Excel Shape:", excel_df.shape)


password = getpass("\nEnter MySQL password: ")

mysql_df = load_mysql(
    host="127.0.0.1",
    username="agentic_user",
    password=password,
    database="agentic_ai_db",
    table_name="bank_customers"
)

print("\nMySQL loaded successfully!")
print("MySQL Shape:", mysql_df.shape)

print("\nMySQL Dataset:")
print(mysql_df.to_string(index=False))