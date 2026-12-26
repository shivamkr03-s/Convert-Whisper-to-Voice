import { readFileSync } from 'node:fs'
import assert from 'node:assert/strict'
globalThis.location={protocol:'file:'}
const {local}=await import('../frontend/src/portable.ts')
const audio=readFileSync(new URL('../sample_audio/synthetic-noise.wav',import.meta.url)).toString('base64')
assert.equal(local('system/status').models.dsp,true)
for(const denoise of [false,true]){
 const q=local('audio/convert',{method:'dsp',audio,denoise},'POST')
 const result=local('jobs/'+q.id,null,'GET')
 assert.equal(result.stage,'Done')
 assert.notEqual(result.output,audio)
 assert.equal(result.output.length,audio.length)
 assert.equal(Buffer.from(result.output,'base64').toString('ascii',0,4),'RIFF')
 local('jobs/'+q.id,null,'DELETE')
}
assert.throws(()=>local('audio/convert',{method:'proposed',audio},'POST'))
console.log('Portable WAV and method checks passed')
