import logging
from sqlalchemy.ext.asyncio import AsyncSession

from churn.data.loader import DataLoader
from churn.db.repository import CustomerDataRepository

logger = logging.getLogger(__name__)

_CSV_TO_DB = {
    "customerID": "customer_id",
    "gender": "gender",
    "SeniorCitizen": "senior_citizen",
    "Partner": "partner",
    "Dependents": "dependents",
    "tenure": "tenure",
    "PhoneService": "phone_service",
    "MultipleLines": "multiple_lines",
    "InternetService": "internet_service",
    "OnlineSecurity": "online_security",
    "OnlineBackup": "online_backup",
    "DeviceProtection": "device_protection",
    "TechSupport": "tech_support",
    "StreamingTV": "streaming_tv",
    "StreamingMovies": "streaming_movies",
    "Contract": "contract",
    "PaperlessBilling": "paperless_billing",
    "PaymentMethod": "payment_method",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
    "Churn": "churn",
}


async def seed_dataset_if_empty(session: AsyncSession, csv_path: str = "data/telco.csv"):
    repo = CustomerDataRepository(session)
    if await repo.exists():
        logger.info("customer_data already populated — skipping seed")
        return

    logger.info("customer_data is empty — seeding from %s", csv_path)
    df = DataLoader().load(csv_path)
    df = df.rename(columns=_CSV_TO_DB)

    keep = list(_CSV_TO_DB.values())
    df = df[[c for c in keep if c in df.columns]]

    rows = df.to_dict(orient="records")
    await repo.bulk_insert(rows)
    logger.info("Seeded %d rows into customer_data", len(rows))
