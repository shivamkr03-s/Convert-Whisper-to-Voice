"""Dependency-light local runner for the compiled preview and the same service layer."""
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlsplit, parse_qsl
import json
import mimetypes
import logging
import os
from backend import service, store

DIST=store.ROOT/'frontend/preview'
PORT=int(os.getenv('SWAR_PORT','8765'))


class Handler(BaseHTTPRequestHandler):
    def send(self,status,data,name=None):
        if not name:
            data=json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
        self.send_response(status)
        typ=mimetypes.guess_type(name)[0] if name else 'application/json'
        self.send_header('Content-Type',typ or 'application/octet-stream')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.send_header('X-Frame-Options','DENY')
        if self.path.startswith('/api/') and name:
            self.send_header('Content-Disposition','attachment; filename="'+name+'"')
        self.end_headers()
        self.wfile.write(data)

    def route(self):
        host=self.headers.get('Host')
        if host not in (f'127.0.0.1:{PORT}',f'localhost:{PORT}') or self.headers.get('Origin') not in (None,'http://'+host):
            return self.send(403,{})
        url=urlsplit(self.path)
        if not url.path.startswith('/api/'):
            p=(DIST/url.path.lstrip('/')).resolve() if url.path!='/' else DIST/'index.html'
            if not p.is_relative_to(DIST) or not p.is_file():
                return self.send(404,{})
            return self.send(200,p.read_bytes(),p.name)
        try:
            n=int(self.headers.get('Content-Length',0))
            if not 0<=n<=33_000_000:
                return self.send(413,{'detail':'Too large'})
            d=json.loads(self.rfile.read(n)) if n else {}
            if not isinstance(d,dict):
                raise ValueError('Expected JSON object')
            out=service.dispatch(self.command,url.path[5:],dict(parse_qsl(url.query)),d)
            if isinstance(out,tuple):
                return self.send(200,*out)
            self.send(200,out)
        except KeyError:
            self.send(404,{'detail':'Missing ID or field'})
        except (ValueError,TypeError) as e:
            self.send(422,{'detail':str(e)})
        except Exception:
            logging.exception('Request failed')
            self.send(500,{'detail':'Local service failed'})

    do_GET=do_DELETE=do_POST=route


class Server(ThreadingHTTPServer):
    def service_actions(self):
        service.prune()


if __name__=='__main__':
    store.init()
    print(f'SwarAI http://127.0.0.1:{PORT}',flush=True)
    Server(('127.0.0.1',PORT),Handler).serve_forever()
