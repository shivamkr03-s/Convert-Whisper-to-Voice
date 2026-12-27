"""Authenticated, conversion-only mobile companion. Bind to loopback ONLY.

Use a private TLS reverse proxy such as Tailscale Serve after explicit owner
approval; never use a public tunnel, expose the existing API, or save history.
"""
import argparse
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Literal

import requests
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT=Path(__file__).resolve().parent/'mobile'
UPSTREAM='http://127.0.0.1:8000'
MODES=('dsp','regen','baseline','conformer','proposed','baseline_exp','conformer_exp','proposed_exp',
       'baseline_residual_exp','conformer_residual_exp','proposed_residual_exp')
JOB_ID=re.compile(r'^[a-f0-9]{32}$')
MAX_BODY=17_000_000

class Conversion(BaseModel):
    audio:str|None=Field(default=None,max_length=16_000_000)
    method:Literal['dsp','regen','baseline','conformer','proposed','baseline_exp','conformer_exp','proposed_exp',
                   'baseline_residual_exp','conformer_residual_exp','proposed_residual_exp']
    denoise:bool=True
    keepDuration:bool=True
    careful:bool=True
    reviewOnly:bool=False
    transcript:str|None=Field(default=None,max_length=20000)

def forward(method,path,body=None):
    # Fixed destination, no user-controlled URL, no proxy environment/redirects.
    try:
        with requests.Session() as session:
            session.trust_env=False
            response=session.request(method,UPSTREAM+path,json=body,timeout=(3,15),allow_redirects=False)
    except requests.RequestException:
        raise HTTPException(503,'Start the laptop GPU workspace first.')
    if not 200<=response.status_code<300:
        try:detail=response.json().get('detail')
        except (ValueError,AttributeError):detail=None
        if response.status_code in (404,422,429) and isinstance(detail,str):
            raise HTTPException(response.status_code,detail)
        raise HTTPException(502,'Local GPU API rejected this request.')
    try:return response.json()
    except ValueError:raise HTTPException(502,'Invalid local GPU API response.')

def create_app(access_code,upstream=forward):
    if len(access_code)<24:raise ValueError('Use a strong one-session access code.')
    app=FastAPI(title='SwarAI Mobile Companion',docs_url=None,redoc_url=None,openapi_url=None)
    jobs={};lock=threading.RLock()
    def authorize(request:Request):
        code=request.headers.get('X-SwarAI-Access','')
        if not secrets.compare_digest(code.encode('utf-8'),access_code.encode('utf-8')):
            raise HTTPException(401,'Enter the private access code shown on the laptop.')
    @app.middleware('http')
    async def protect(request:Request,call_next):
        if request.method=='POST':
            # The browser authenticates with a non-simple header; cross-origin
            # requests receive no CORS permission. Limit bodies before parsing.
            length=request.headers.get('content-length','')
            if not length.isdigit() or int(length)>MAX_BODY:
                from fastapi.responses import JSONResponse
                return JSONResponse({'detail':'Missing or oversized request body.'},413)
        response=await call_next(request)
        response.headers.update({'Cache-Control':'no-store','X-Content-Type-Options':'nosniff',
            'Referrer-Policy':'no-referrer','X-Frame-Options':'DENY',
            'Permissions-Policy':'microphone=(self), camera=(), geolocation=()',
            'Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self' blob:; img-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"})
        return response
    @app.get('/')
    def page():return FileResponse(ROOT/'index.html',media_type='text/html')
    @app.get('/mobile.js')
    def javascript():return FileResponse(ROOT/'mobile.js',media_type='text/javascript')
    @app.get('/mobile.css')
    def stylesheet():return FileResponse(ROOT/'mobile.css',media_type='text/css')
    @app.get('/api/status',dependencies=[Depends(authorize)])
    def status():
        data=upstream('GET','/api/system/status')
        return {'device':str(data.get('device','Laptop GPU')), 'models':{m:bool(data.get('models',{}).get(m)) for m in MODES}}
    def prune():
        now=time.monotonic()
        for key,t in list(jobs.items()):
            if now-t>900:jobs.pop(key,None)
    @app.post('/api/convert',status_code=202,dependencies=[Depends(authorize)])
    def convert(data:Conversion):
        if not data.audio and not (data.method=='regen' and data.transcript and not data.reviewOnly):
            raise HTTPException(422,'Record or upload an audio clip first.')
        with lock:
            prune()
            if len(jobs)>=16:raise HTTPException(429,'Too many recent jobs. Retry later.')
            payload=data.model_dump();payload['save']=False
            result=upstream('POST','/api/audio/convert',payload)
            key=str(result.get('id',''))
            if not JOB_ID.fullmatch(key):raise HTTPException(502,'Invalid local job identifier.')
            jobs[key]=time.monotonic()
        return {'id':key}
    @app.get('/api/jobs/{key}',dependencies=[Depends(authorize)])
    def job(key:str):
        with lock:
            prune()
            if not JOB_ID.fullmatch(key) or key not in jobs:raise HTTPException(404,'Unknown companion job.')
        result=upstream('GET','/api/jobs/'+key)
        return {k:result[k] for k in ('stage','output','rate','seconds','transcript','warning','error') if k in result}
    @app.delete('/api/jobs/{key}',dependencies=[Depends(authorize)])
    def discard(key:str):
        with lock:
            prune()
            if not JOB_ID.fullmatch(key) or key not in jobs:raise HTTPException(404,'Unknown companion job.')
            result=upstream('DELETE','/api/jobs/'+key);jobs.pop(key,None)
        return {'ok':bool(result.get('ok'))}
    # No dataset, history, file, admin, model installation, or training routes.
    return app

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8766)
    args=parser.parse_args()
    if not 1024<=args.port<=65535:parser.error('Choose a local non-privileged port.')
    code=secrets.token_urlsafe(24)
    print('SwarAI Mobile Companion - PRIVATE LOOPBACK ONLY',flush=True)
    print('One-session access code (do not share): '+code,flush=True)
    print(f'Local check: http://127.0.0.1:{args.port}/',flush=True)
    print('For phone access, separately configure approved PRIVATE HTTPS Serve. Never enable Funnel.',flush=True)
    import uvicorn
    uvicorn.run(create_app(code),host='127.0.0.1',port=args.port,proxy_headers=False,access_log=False)

if __name__=='__main__':main()
