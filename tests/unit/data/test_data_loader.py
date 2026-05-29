import pytest
from churn.data.loader import DataLoader


def test_load_invalid_path():
    loader = DataLoader()

    with pytest.raises(FileNotFoundError):
        loader.load("invalid.csv")