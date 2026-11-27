from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_openapi_endpoint():
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "/tickets" in response.json()["paths"]


def test_swagger_docs():
    response = client.get("/docs")

    assert response.status_code == 200


def test_invalid_ticket_data():
    response = client.post(
        "/tickets",
        json={
            "customer_reference": "CUST001",
            "subject": "",
            "description": "Payment failed",
            "priority": "invalid"
        }
    )

    assert response.status_code == 422


def test_unknown_endpoint():
    response = client.get("/unknown-endpoint")

    assert response.status_code == 404