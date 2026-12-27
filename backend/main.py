"""Full application. Serve only on localhost or behind an authenticated gateway."""
import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from typing import Literal
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from backend import service, store


@asynccontextmanager
async def lifespan(app):
    store.init()
    async def expire():
        while True:
            await asyncio.sleep(30)
            service.prune()
    task = asyncio.create_task(expire())
    yield
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


app = FastAPI(title='SwarAI',version='0.1.0',lifespan=lifespan)
origins = [f'http://{host}:{port}' for port in (5173,8000) for host in ('localhost','127.0.0.1')]
app.add_middleware(CORSMiddleware,allow_origins=origins,allow_methods=['GET','POST','DELETE'],allow_headers=['Content-Type'])


@app.middleware('http')
async def local(request:Request, call_next):
    if request.url.hostname not in ('127.0.0.1','localhost','testserver') or request.headers.get('origin') not in [None,*origins]:
        return Response(status_code=403)
    if request.method=='POST':
        if not request.headers.get('content-length','').isdigit() or int(request.headers['content-length'])>33_000_000:
            return Response(status_code=413)
    response = await call_next(request)
    response.headers['Cache-Control']='no-store'
    response.headers['X-Frame-Options']='DENY'
    return response


class Clip(BaseModel):
    audio:str=Field(max_length=16_000_000,description='Base64 audio without data URI prefix')


class Conversion(BaseModel):
    audio:str|None=Field(default=None,max_length=16_000_000)
    method:Literal['dsp','regen','baseline','conformer','proposed','baseline_exp','conformer_exp','proposed_exp','baseline_residual_exp','conformer_residual_exp','proposed_residual_exp']
    denoise:bool=True
    save:bool=False
    keepDuration:bool=True
    transcript:str|None=Field(default=None,max_length=20000)
    careful:bool=True
    reviewOnly:bool=False


class Speaker(BaseModel):
    consent:bool


class Pair(BaseModel):
    speaker:str
    sentence:str
    condition:str
    normal:str
    whisper:str


class Job(BaseModel):
    id:str


def handle(request, body=None):
    try:
        result=service.dispatch(request.method,request.url.path[5:],dict(request.query_params),body.model_dump() if body else {})
    except KeyError:
        raise HTTPException(404,'Unknown ID or route')
    except ValueError as e:
        raise HTTPException(422,str(e))
    if isinstance(result,tuple):
        data,name=result
        return Response(data,media_type='audio/wav' if name.endswith('.wav') else 'application/octet-stream',
                        headers={'Content-Disposition':f'attachment; filename="{name}"'})
    return result


def read(request:Request):
    return handle(request)


def by_id(request:Request,id:str):
    return handle(request)


def clip(request:Request, data:Clip):
    return handle(request,data)


for route in ['health','models','system/status','history','dataset/statistics','dataset/export',
              'dataset/sentence','model/metrics','model/training-history']:
    app.add_api_route('/api/'+route,read,methods=['GET'])
for route in ['jobs/{id}','audio/{id}','audio/{id}/download']:
    app.add_api_route('/api/'+route,by_id,methods=['GET'])
for route in ['jobs/{id}','history/{id}','dataset/speaker/{id}']:
    app.add_api_route('/api/'+route,by_id,methods=['DELETE'])
for route in ['upload','record','analyze','preprocess','transcribe']:
    app.add_api_route('/api/audio/'+route,clip,methods=['POST'])


@app.post('/api/audio/convert',response_model=Job,status_code=202)
def convert(request:Request,data:Conversion):
    return handle(request,data)


@app.post('/api/dataset/speaker')
def register(request:Request,data:Speaker):
    return handle(request,data)


@app.post('/api/dataset/save-pair')
def pair(request:Request,data:Pair):
    return handle(request,data)


dist = store.ROOT/'frontend/dist'
if dist.exists():
    app.mount('/',StaticFiles(directory=dist,html=True))
