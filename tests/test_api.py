from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Welcome to the Credit Card Fraud Detection API"}

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    # Status might be unhealthy if model is not trained in CI, which is fine to just check structure
    assert "status" in response.json()
