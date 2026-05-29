import pandas as pd
from pathlib import Path


class DataLoader:
    def load(self, path: str) -> pd.DataFrame:
        file_path = Path(path)

        if not file_path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")

        df = pd.read_csv(file_path)

        # Clean TotalCharges (Telco-specific issue)
        if "TotalCharges" in df.columns:
            df["TotalCharges"] = df["TotalCharges"].replace(r"^\s*$", None, regex=True)
            df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
            df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

        return df