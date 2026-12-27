import { readFileSync } from 'node:fs'
import assert from 'node:assert/strict'
const read = name => readFileSync(new URL('../web/'+name,import.meta.url),'utf8')
const html=read('index.html')
assert.match(html,/<title>SwarAI/)
const assets=[...html.matchAll(/(?:src|href)="\/(assets\/[^"]+)"/g)].map(x=>x[1])
assert.equal(assets.length,2)
for (const name of assets) {
 const body=read(name)
 assert.ok(body.length>1000)
 if(name.endsWith('.js')){
  assert.ok(body.includes('getUserMedia') && body.includes('Record audio'))
  assert.ok(body.includes('No usable signal'))
  // Exactly one intentional user-clicked link to the private local research UI; never send browser requests there.
  assert.ok(body.includes('Open local GPU workspace') && body.includes('http://127.0.0.1:8000/'))
  assert.ok(!body.includes('Shivam Kumar') && !body.replace('http://127.0.0.1:8000/','').includes('127.0.0.1'))
  assert.ok(!body.includes('fetch(`/api/'))
 }
}
console.log('SwarAI browser build validated')


// Validate actual referenced neural chunks and same-origin worker bundle.
const main=read(assets.find(x=>x.endsWith('.js')))
const neural=main.match(/neural-[\w-]+\.js/)?.[0]
assert.ok(neural,'Missing neural client bundle')
const worker=read('assets/'+neural).match(/neural-worker-[\w-]+\.js/)?.[0]
assert.ok(worker,'Missing neural worker bundle')
const workerJs=read('assets/'+worker)
assert.doesNotMatch(workerJs,/ggml-base-hi\.bin/, "Compact selection must never substitute a legacy full model")
assert.match(workerJs,/ggml-whisper-base-hindi-q8_0\.bin/)
assert.match(workerJs,/9b33b6720f0a5ee7e979ecc63765e995ef932d9c24d259639aca32b7f005d955/)
assert.match(workerJs,/getCachedModelByUrl/)
assert.match(workerJs,/vendor\/whisper-wasm\/index\.es\.js/)
assert.match(workerJs,/mms-tts-hin/)
assert.ok(read('vendor/whisper-wasm/index.es.js').length>10000)
assert.ok(read('vendor/whisper-wasm/libmain-D9-QM3iM.mjs').length>1000000)
assert.match(read('vendor/whisper-wasm/LICENSE'),/MIT License/)
const config=JSON.parse(readFileSync(new URL('../vercel.json',import.meta.url),'utf8'))
const headers=Object.fromEntries(config.headers.flatMap(x=>x.headers.map(h=>[h.key,h.value])))
assert.equal(headers['Cross-Origin-Opener-Policy'],'same-origin')
assert.equal(headers['Cross-Origin-Embedder-Policy'],'require-corp')
assert.match(headers['Permissions-Policy'],/microphone=\(self\)/)
assert.match(main,/Review or generate transcript/)
assert.match(main,/Dataset studio/)
console.log('Neural browser bundles, private dataset UI and isolation headers validated')

assert.match(workerJs,/ggml-hindi-small-q5_1\.bin/)
assert.match(workerJs,/6813fed7ffa6c3fa14490c1f1788d2d8b6e3b7badf59a2f75fb4c5c21cf00f3f/)
for(const label of ['Voice tone','Speaking speed','Swap readings','Hindi Small','Cancel','Laptop GPU methods'])assert.ok(main.includes(label),label)
