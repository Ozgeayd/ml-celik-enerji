from pathlib import Path

# Tüm rastgelelik bu sayıya bağlı -> sonuçlar her çalıştırmada aynı çıkar
RANDOM_STATE = 42
TEST_SIZE = 0.2

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "steel_energy.csv"
FIG_DIR = ROOT / "figures"