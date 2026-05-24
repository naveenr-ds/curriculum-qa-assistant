import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import patch
from api.main import app

@pytest.fixture
def mock_get_model_path():
    with patch('api.main.get_model_path', return_value='/app/models/quantized') as mock:
        yield mock

@pytest.fixture
def mock_generate_answer():
    with patch('api.main.generate_answer', return_value='Test answer') as mock:
        yield mock

@pytest.fixture
def mock_get_model_and_tokenizer():
    with patch('api.main.get_model'), patch('api.main.get_tokenizer'):
        yield

@pytest.mark.asyncio
async def test_health_returns_200(mock_get_model_path):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True

@pytest.mark.asyncio
async def test_generate_returns_answer(mock_get_model_and_tokenizer, mock_generate_answer, mock_get_model_path):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.post("/generate", json={"question": "Test?"})
    assert response.status_code == 200
    assert response.json()["answer"] == "Test answer"

@pytest.mark.asyncio
async def test_generate_empty_question_returns_422(mock_get_model_and_tokenizer):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.post("/generate", json={"question": ""})
    assert response.status_code == 422

@pytest.mark.asyncio
async def test_generate_latency_is_positive(mock_get_model_and_tokenizer, mock_generate_answer, mock_get_model_path):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.post("/generate", json={"question": "Test?"})
    assert response.status_code == 200
    assert response.json()["latency_ms"] >= 0

@pytest.mark.asyncio
async def test_batch_accepts_multiple_questions(mock_get_model_and_tokenizer, mock_generate_answer, mock_get_model_path):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.post("/batch", json=[{"question": "Q1"}, {"question": "Q2"}])
    assert response.status_code == 200
    assert len(response.json()) == 2

@pytest.mark.asyncio
async def test_batch_rejects_more_than_10():
    reqs = [{"question": f"Q{i}"} for i in range(11)]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.post("/batch", json=reqs)
    assert response.status_code == 422
