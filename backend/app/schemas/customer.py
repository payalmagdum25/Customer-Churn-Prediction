
from pydantic import BaseModel, ConfigDict


class CustomerInput(BaseModel):
    """
    Customer information received by the prediction API.

    All fields are optional and nullable.
    The churned target column is intentionally excluded.
    """

    model_config = ConfigDict(
        extra="forbid"
    )

    customer_id: str | None = None

    gender: str | None = None

    senior_citizen: int | None = None

    tenure_months: float | None = None

    contract: str | None = None

    internet_service: str | None = None

    monthly_charges: float | None = None

    total_charges: float | None = None

    num_support_calls: float | None = None

    late_payments: float | None = None

    payment_method: str | None = None

    retention_call_outcome: str | None = None
