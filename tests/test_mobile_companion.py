"""Regression tests: companion cannot browse private data or read other local jobs."""
import pytest
from fastapi.testclient import TestClient
from backend.mobile_companion import create_app,MAX_BODY

CODE='fixture-only-long-test-code-12345'
JOB='a'*32
def test_mobile_auth_and_job_scope():
    calls=[]
    def upstream(method,path,body=None):
        calls.append((method,path,body))
        if path=='/api/system/status':return {'device':'GPU','models':{'regen':True,'baseline_residual_exp':True},'private':'ignored'}
        if path=='/api/audio/convert':return {'id':JOB}
        if method=='DELETE':return {'ok':True}
        return {'stage':'Done','seconds':.01,'output':'fixture-only','unrelated':'ignored'}
    c=TestClient(create_app(CODE,upstream))
    headers={'X-SwarAI-Access':CODE}
    assert c.get('/').status_code==200
    assert 'frame-ancestors' in c.get('/').headers['content-security-policy']
    assert c.get('/api/status').status_code==401 and not calls
    assert c.get('/api/status',headers={'X-SwarAI-Access':'wrong'}).status_code==401
    assert c.get('/api/status',headers=headers).json()['models']['regen']
    assert c.get('/api/history',headers=headers).status_code==404
    assert c.get('/api/dataset/export',headers=headers).status_code==404
    assert c.get('/api/jobs/'+JOB,headers=headers).status_code==404
    assert c.get('/api/jobs/'+('b'*32),headers=headers).status_code==404
    assert c.post('/api/convert',headers=headers,json={'audio':'xxx','method':'dsp','save':True}).status_code==202
    assert calls[-1][2]['save'] is False
    assert c.get('/api/jobs/'+JOB,headers={'X-SwarAI-Access':'wrong'}).status_code==401
    assert c.get('/api/jobs/'+JOB,headers=headers).json()=={'stage':'Done','output':'fixture-only','seconds':.01}
    assert c.delete('/api/jobs/'+JOB,headers=headers).json()['ok']
    assert c.get('/api/jobs/'+JOB,headers=headers).status_code==404
    assert c.post('/api/convert',headers=headers,json={'method':'dsp'}).status_code==422
    assert c.post('/api/convert',headers={**headers,'content-length':str(MAX_BODY+1)},content=b'{}').status_code==413
    assert 'access-control-allow-origin' not in c.get('/api/status',headers={**headers,'Origin':'https://unrelated.invalid'}).headers

def test_weak_code_rejected():
    with pytest.raises(ValueError):create_app('1234')
