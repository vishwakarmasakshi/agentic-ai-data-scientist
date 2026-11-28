from core.data_validator import validate_data
from core.data_loader import load_data
from getpass import getpass


print("Agentic AI Data Scientist V2")

print("\nSelect Data Source:")

print("1. CSV")
print("2. Excel")
print("3. MySQL")

choice = input("\nEnter your choice: ").strip().lower()


try:

    if choice in ["1", "csv"]:

        file_path = input("Enter CSV file path: ")

        df = load_data(
            source_type="csv",
            file_path=file_path
        )

    elif choice in ["2", "excel"]:

        file_path = input("Enter Excel file path: ")

        df = load_data(
            source_type="excel",
            file_path=file_path
        )

    elif choice in ["3", "mysql"]:

        host = input("Enter MySQL host: ")

        username = input("Enter username: ")

        password = getpass("Enter password: ")

        database = input("Enter database name: ")

        table_name = input("Enter table name: ")

        df = load_data(
            source_type="mysql",
            host=host,
            username=username,
            password=password,
            database=database,
            table_name=table_name
        )

    else:
        raise ValueError("Invalid choice")

    print("\nDataset loaded successfully!")

    print("\nDataset Shape:")
    print(df.shape)

    print("\nDataset Preview:")
    print(df.head().to_string(index=False))

    print("\nColumn Names:")
    print(df.columns.tolist())

    report = validate_data(df)

    print("\n===== DATA VALIDATION REPORT =====")

    print("\nTotal Rows:", report["rows"])
    print("Total Columns:", report["columns"])

    print("\nTotal Missing Values:",
          report["total_missing"])

    print("\nMissing Values per Column:")
    print(report["missing_values"])

    print("\nMissing Value Percentage:")
    print(report["missing_percentage"])

    print("\nDuplicate Rows:",
          report["duplicate_rows"])

    print("\nNumerical Columns:")
    print(report["numerical_columns"])

    print("\nCategorical Columns:")
    print(report["categorical_columns"])

    print("\nData Types:")
    print(report["data_types"])

    print("\nUnique Values:")
    print(report["unique_values"])

    print("\nConstant Columns:")
    print(report["constant_columns"])

    print("\nCompletely Empty Columns:")
    print(report["empty_columns"])

    print("\nInfinite Values:",
          report["infinite_values"])

    print("\nDataset Memory:",
          report["memory_mb"], "MB")

    print("Available RAM:",
          report["available_ram_gb"], "GB")

    print("\nData validation completed successfully!")


except Exception as error:

    print("\nError:", error)