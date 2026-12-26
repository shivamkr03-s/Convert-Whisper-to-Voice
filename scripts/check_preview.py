"""End-to-end smoke check against a temporary local instance."""
import json
import tempfile
from http.client import HTTPConnection
from threading import Thread
from pathlib import Path
import time
from backend import store,preview,service
from tests.test_core import fixture,decode


def check():
    with tempfile.TemporaryDirectory() as d:
        store.HOME=Path(d)
        store.init()
        with preview.Server(('127.0.0.1',0),preview.Handler) as server:
            preview.PORT=server.server_port
            Thread(target=server.serve_forever,daemon=True).start()

            def call(path,body=None):
                conn=HTTPConnection('127.0.0.1',preview.PORT,timeout=4)
                conn.request('POST' if body else 'GET',path,json.dumps(body) if body else None)
                resp=conn.getresponse()
                assert resp.status==200,resp.status
                payload=resp.read()
                conn.close()
                return json.loads(payload) if path.startswith('/api') else payload

            assert b'id="root"' in call('/')
            assert call('/api/health')['ok']
            payload={'audio':service.b64(fixture())}
            assert call('/api/audio/analyze',payload)['rate']==16000
            job=call('/api/audio/convert',dict(payload,method='dsp'))
            for _ in range(10):
                time.sleep(.15)
                result=call('/api/jobs/'+job['id'])
                if result['stage']=='Done':
                    break
            x=decode(service.unpack(result['output']))
            assert len(x)>1000
            assert call('/api/history')==[]
            server.shutdown()
            print('HTTP conversion passed',len(x),'samples')


if __name__=='__main__':
    check()
