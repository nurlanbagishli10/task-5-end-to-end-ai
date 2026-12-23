import pytest
from fastapi.testclient import TestClient

from analyzer.model import SentimentModel
from app.main import app


@pytest.fixture(scope="session")
def model() -> SentimentModel:
    return SentimentModel()


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client
