import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
CLEAN_DIR = os.path.join(DATA_DIR, "clean")
WAREHOUSE_DIR = os.path.join(DATA_DIR, "warehouse")


def uri(path: str) -> str:
    """Chemin local -> forme acceptée par Spark sous Windows (slashs)."""
    return path.replace("\\", "/")
