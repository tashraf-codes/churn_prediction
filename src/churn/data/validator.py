import pandas as pd
from pandera.errors import SchemaError

from churn.data.schemas import get_raw_data_schema


class SchemaValidator:
    def __init__(self):
        self.schema = get_raw_data_schema()

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            return self.schema.validate(df)
        except SchemaError as e:
            raise ValueError(f"Data validation failed: {e}")