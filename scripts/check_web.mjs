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
  assert.ok(!body.includes('Shivam Kumar') && !body.includes('127.0.0.1'))
  assert.ok(!body.includes('fetch(`/api/'))
 }
}
console.log('SwarAI browser build validated')
