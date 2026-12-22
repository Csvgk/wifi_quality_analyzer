from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
TRAINING_FILE = BASE_DIR / "data" / "wifi_training.csv"
ANALYSIS_FILE = BASE_DIR / "data" / "wifi_analysis.csv"

FEATURES = ["Download", "Upload", "PacketLoss"]


#2
def load_data(file: Path) -> pd.DataFrame:
    return pd.read_csv(file)


#3
def normalize(X: pd.DataFrame, X_min: pd.Series, X_max: pd.Series) -> pd.DataFrame:
    return (X - X_min) / (X_max - X_min)


#7
def get_rules(df: pd.DataFrame) -> dict:
    good = df[df["Expected"] == 1]
    return {
        "Download": good["Download"].min(),
        "Upload": good["Upload"].min(),
        "PacketLoss": good["PacketLoss"].max(),
    }


def get_expected(X: pd.DataFrame, rules: dict) -> pd.Series:
    is_good = (
        (X["Download"] >= rules["Download"])
        & (X["Upload"] >= rules["Upload"])
        & (X["PacketLoss"] <= rules["PacketLoss"])
    )
    return is_good.astype(int)
