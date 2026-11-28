from core.data_loader import load_csv, load_excel

csv_df = load_csv("data/Churn_Modelling.csv")

excel_df = load_excel("data/sample_customers.xlsx")

print("CSV loaded successfully!")
print("CSV Shape:", csv_df.shape)

print("\nExcel loaded successfully!")
print("Excel Shape:", excel_df.shape)

print("\nExcel Dataset:")
print(excel_df.to_string(index=False))