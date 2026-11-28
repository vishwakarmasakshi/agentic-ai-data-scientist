import pandas as pd
import numpy as np
import psutil

print("Agentic AI Data Scientist V2")

print("Pandas version:", pd.__version__)
print("NumPy version:", np.__version__)

ram = psutil.virtual_memory()

print("Total RAM:", round(ram.total / (1024**3), 2), "GB")
print("Available RAM:", round(ram.available / (1024**3), 2), "GB")

print("Project environment initialized successfully!")