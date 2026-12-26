import pytest
pytest.importorskip('fastapi')
from fastapi.testclient import TestClient
from backend.main import app
from backend import store,service
from tests.test_core import fixture


def test_routes(tmp_path,monkeypatch):
    monkeypatch.setattr(store,'HOME',tmp_path)
    monkeypatch.setattr(service,'MODELS',tmp_path)
    with TestClient(app) as c:
        assert c.get('/api/health').json()['ok']
        assert c.get('/api/history').json()==[]
        assert c.get('/api/jobs/invalid').status_code==404
        assert c.post('/api/audio/analyze',json={'audio':''}).status_code==422
        assert c.post('/api/audio/analyze',json={'audio':service.b64(fixture())}).status_code==200
        assert c.post('/api/audio/convert',json={'audio':service.b64(fixture()),'method':'baseline'}).status_code==422
        assert c.get('/api/history',headers={'Origin':'https://example.org'}).status_code==403
