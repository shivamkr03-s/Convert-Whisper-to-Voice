import assert from 'node:assert/strict'
import {SingleModelSession} from '../frontend/src/worker-session.ts'
let count=0,live=0,maxLive=0,lastStage='',gateResolve
function make(){const worker={id:++count,dead:false,terminate(){if(!this.dead){this.dead=true;live--}}};live++;maxLive=Math.max(maxLive,live);return worker}
async function run(worker,data,progress){
 assert.equal(worker.dead,false)
 if(data.wait)await new Promise(resolve=>{gateResolve=resolve})
 if(data.fail)throw Error('load failed')
 progress(data.task)
 return worker.id
}
const pool=new SingleModelSession(make,run,40)
const progress=s=>lastStage=s
assert.equal(await pool.prepare('asr:hi',{task:'prepare-asr'},progress),true)
assert.equal(await pool.execute('asr:hi',{task:'asr'},progress),1)
assert.equal(await pool.execute('asr:hi',{task:'asr'},progress),1)
assert.equal(count,1)
assert.equal(await pool.execute('tts:hi',{task:'tts'},progress),2)
assert.equal(await pool.execute('tts:hi',{task:'tts'},progress),2)
assert.equal(count,2);assert.equal(live,1);assert.equal(maxLive,1)
const pending=pool.execute('tts:hi',{task:'tts',wait:true},progress)
assert.equal(await pool.prepare('asr:en',{task:'prepare-asr'},progress),false)
await assert.rejects(()=>pool.execute('asr:en',{task:'asr'},progress),/Another conversion/)
gateResolve();assert.equal(await pending,2)
await assert.rejects(()=>pool.execute('tts:hi',{task:'tts',fail:true},progress),/load failed/)
assert.equal(live,0)
assert.equal(await pool.execute('tts:hi',{task:'tts'},progress),3)
await new Promise(resolve=>setTimeout(resolve,65))
assert.equal(live,0)
assert.equal(await pool.prepare('asr:en',{task:'prepare-asr',fail:true},progress),false)
assert.equal(live,0)
assert.equal(await pool.execute('asr:en',{task:'asr'},progress),5)
pool.dispose();assert.equal(live,0);assert.equal(maxLive,1)
const prep=pool.prepare('asr:hi',{task:'prepare-asr',wait:true},progress)
await Promise.resolve()
const switchStage=pool.execute('tts:hi',{task:'tts'},progress)
gateResolve()
assert.equal(await prep,true)
assert.equal(await switchStage,7)
pool.dispose()
assert.equal(live,0);assert.equal(maxLive,1)
console.log('Model reuse, single resident worker, concurrency, failure and idle cleanup passed')
