from pydantic import ValidationError
from app.schemas.customer import CustomerInput

def test_valid_customer():

    customer = CustomerInput(
        tenure_months=24,
        contract="Month-to-month",
        monthly_charges=75.50,
        internet_service="Fiber optic"
    )

    print("\nValid customer:")
    print(customer.model_dump())


def test_missing_fields():

    customer = CustomerInput(
        tenure_months=24
    )

    print("\nCustomer with missing fields:")
    print(customer.model_dump())


def test_null_fields():

    customer = CustomerInput(
        tenure_months=None,
        contract=None,
        monthly_charges=None
    )

    print("\nCustomer with null fields:")
    print(customer.model_dump())


def test_invalid_numeric_input():

    try:
        CustomerInput(
            tenure_months="not-a-number"
        )

    except ValidationError as error:
        print("\nInvalid numeric input rejected:")
        print(error)


def test_unexpected_field():

    try:
        CustomerInput(
            tenure_months=24,
            churned="Yes"
        )

    except ValidationError as error:
        print("\nUnexpected field rejected:")
        print(error)


if __name__ == "__main__":

    test_valid_customer()
    test_missing_fields()
    test_null_fields()
    test_invalid_numeric_input()
    test_unexpected_field()

    print("\nAll schema checks completed.")
