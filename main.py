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


except Exception as error:

    print("\nError:", error)