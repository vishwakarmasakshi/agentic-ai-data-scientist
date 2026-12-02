import os
import re
import secrets
import subprocess

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

os.chdir(ROOT)


def create_env(filename, values):

    path = ROOT / filename

    if path.exists():
        print(f"Preserving existing {filename}")
    else:
        with path.open("x") as file:
            file.write(
                "\n".join(
                    f"{key}={value}"
                    for key, value in values.items()
                ) + "\n"
            )

        print(f"Created {filename}")

    path.chmod(0o600)

    return dict(
        line.split("=", 1)
        for line in path.read_text().splitlines()
        if "=" in line and not line.startswith("#")
    )


database = create_env(
    ".env.docker",
    {
        "MYSQL_DATABASE": "agentic_ai_db",
        "MYSQL_USER": "agentic_user",
        "MYSQL_PASSWORD": secrets.token_hex(16),
        "MYSQL_ROOT_PASSWORD": secrets.token_hex(24)
    }
)

reader = create_env(
    ".env.mysql-reader",
    {
        "MYSQL_HOST": "mysql",
        "MYSQL_PORT": "3306",
        "MYSQL_DATABASE": "agentic_ai_db",
        "MYSQL_USER": "agentic_reader",
        "MYSQL_PASSWORD": secrets.token_hex(16)
    }
)

password = reader["MYSQL_PASSWORD"]

if not re.fullmatch(r"[a-fA-F0-9]+", password):
    raise ValueError(
        "Expected a hexadecimal reader password"
    )

if (
    database["MYSQL_DATABASE"] != "agentic_ai_db"
    or reader["MYSQL_DATABASE"] != "agentic_ai_db"
    or reader["MYSQL_USER"] != "agentic_reader"
):
    raise ValueError("Unexpected database configuration")


for directory in ["data", "outputs", "outputs/mlflow"]:

    (ROOT / directory).mkdir(
        parents=True,
        exist_ok=True
    )


subprocess.run(
    ["docker", "compose", "config", "--quiet"],
    check=True
)


subprocess.run(
    [
        "docker", "compose", "up",
        "-d", "--wait",
        "--wait-timeout", "120",
        "mysql"
    ],
    check=True
)


sql = f"""
CREATE USER IF NOT EXISTS
'agentic_reader'@'%'
IDENTIFIED BY '{password}';

GRANT SELECT ON agentic_ai_db.*
TO 'agentic_reader'@'%';
"""


subprocess.run(
    [
        "docker", "compose", "exec", "-T",
        "mysql", "sh", "-c",
        'MYSQL_PWD="$MYSQL_ROOT_PASSWORD" mysql -u root'
    ],
    input=sql,
    text=True,
    check=True
)


print("\nDocker configuration completed!")
print("MySQL reader account configured.")
print("Existing credentials preserved.")
print("No customer records modified.")
print("\nStart the application using:")
print("docker compose up -d --build")

