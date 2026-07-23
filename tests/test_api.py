from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"


def test_input_schema_is_available() -> None:
    response = client.get("/v1/schemas/input")
    assert response.status_code == 200
    assert "properties" in response.json()


def test_invalid_empty_messages_are_rejected() -> None:
    response = client.post(
        "/v1/analyze",
        json={"messages": []},
    )
    assert response.status_code == 422
