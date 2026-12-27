import assert from 'node:assert/strict'
import {readFileSync,existsSync} from 'node:fs'
import {runInNewContext} from 'node:vm'
const read=n=>readFileSync(new URL('../web/'+n,import.meta.url),'utf8')
const sw=read('swarai-sw.js'),manifest=JSON.parse(read('swarai.webmanifest')),html=read('index.html')
assert.equal(manifest.display,'standalone')
assert.equal(manifest.start_url,'/')
assert.match(html,/rel="manifest" href="\/swarai.webmanifest"/)
assert.match(html,/serviceWorker.register\('\/swarai-sw.js'\)/)
for(const icon of manifest.icons){
 const b=readFileSync(new URL('../web'+icon.src,import.meta.url))
 assert.equal(b.toString('hex',0,8),'89504e470d0a1a0a')
 const [width,height]=icon.sizes.split('x').map(Number)
 assert.equal(b.readUInt32BE(16),width);assert.equal(b.readUInt32BE(20),height)
}
const listeners={},stored=new Map(),deleted=[]
let offline=false,fetches=0,cacheName=''
const cache={addAll:async paths=>{for(const p of paths){assert.ok(existsSync(new URL('../web'+p,import.meta.url)));stored.set(p,{kind:'cached',path:p})}},match:async p=>stored.get(p)}
const scope={location:{origin:'https://example.invalid'},clients:{claim:async()=>{}},addEventListener:(k,v)=>listeners[k]=v}
runInNewContext(sw,{self:scope,URL,Response,caches:{open:async name=>{cacheName=name;return cache},keys:async()=>[cacheName,'swarai-shell-old','unrelated-app'],delete:async name=>deleted.push(name)},fetch:async r=>{fetches++;if(offline)throw Error('offline');return {kind:'network',path:r.url}}})
async function run(name){let p;listeners[name]({waitUntil:q=>{p=q}});await p}
function request(path,method='GET',mode='cors'){let p;const url=path.startsWith('http')?path:scope.location.origin+path;listeners.fetch({request:{url,method,mode},respondWith:q=>p=q});return p}
await run('install');await run('activate')
assert.ok(deleted.includes('swarai-shell-old')&&!deleted.includes('unrelated-app'))
assert.ok(stored.has('/index.html')&&stored.size>=6)
assert.equal((await request('/','GET','navigate')).kind,'network')
offline=true
assert.equal((await request('/','GET','navigate')).path,'/index.html')
const staticAsset=[...stored.keys()].find(k=>k.endsWith('.js'))
assert.equal((await request(staticAsset)).kind,'cached')
assert.equal(request('/api/audio/convert','POST'),undefined)
assert.equal(request('/recordings/private.wav'),undefined)
assert.equal(request('https://example.com/model.bin'),undefined)
assert.equal(request(staticAsset+'?user=private'),undefined)
assert.ok([...stored.keys()].every(k=>/^(\/index.html|\/swarai\.(webmanifest)|\/swarai-icon-(192|512)\.png|\/assets\/[\w.-]+\.(js|css))$/.test(k)))
console.log('Installable hosted shell, offline navigation, version cleanup and privacy allowlist verified')
