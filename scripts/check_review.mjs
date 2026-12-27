import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {hindiInitials,inspectSignal,forVoice,joinSpeechParts,recognitionWarning,recognizeSpeech,RATE} from '../frontend/src/speech-quality.ts'
import {verifiedBytes} from '../frontend/src/verified-weights.ts'
globalThis.location={protocol:'file:'}
const {local}=await import('../frontend/src/portable.ts')
const audio=readFileSync(new URL('../sample_audio/synthetic-noise.wav',import.meta.url)).toString('base64')
const convert=()=>local('audio/convert',{method:'dsp',audio},'POST')
const one=convert(),two=convert()
assert.notEqual(one.id,two.id)
local('jobs/'+one.id,null,'DELETE')
assert.throws(()=>local('jobs/'+one.id,null,'GET'))
assert.equal(local('jobs/'+two.id,null,'GET').stage,'Done')
local('jobs/'+two.id,null,'DELETE')
assert.equal(forVoice('AI 57','en'),'A I five seven')
assert.equal(forVoice('ख़रीदना ५','hi'),'ख़रीदना पाँच')
assert.throws(()=>forVoice('चार ₹','hi'))
assert.throws(()=>forVoice('a'.repeat(141),'en'))
assert.throws(()=>inspectSignal(new Float32Array(32000).fill(.05)))
assert.throws(()=>inspectSignal(Float32Array.from([NaN])))
const x=Float32Array.from({length:RATE*5},(_,i)=>.005*Math.sin(i*.19))
assert.equal(inspectSignal(x),false)
const clipped=x.slice();clipped.fill(1,0,400)
assert.equal(inspectSignal(clipped),true)
assert.throws(()=>joinSpeechParts([x,new Float32Array(32000)],RATE))
assert.match(recognitionWarning(x,[{text:'पहला दूसरा तीसरा चौथा',timeStart:0,timeEnd:4140}]),/final words/)
let calls=0
const cut=x.slice();cut.fill(0,2.4*RATE,2.85*RATE)
const original='नहीं नहीं नहीं'
const retained=await recognizeSpeech(cut,async()=>{if(calls++)throw Error('timeout');return [{text:original}]},true,undefined,{raw:cut,language:'hi'})
assert.equal(retained.text,original)
assert.match(retained.warning,/failed/)
const blob=Uint8Array.from([1,2,3,4])
const spec={bytes:4,sha:createHash('sha256').update(blob).digest('hex')}
let stored,downloads=0
const cache={match:async()=>stored?.clone(),put:async(_,res)=>{stored=res}}
const fetchOriginal=globalThis.fetch
try{
 for(const response of [new Response('',{status:503}),new Response(blob.slice(1)),new Response(blob.slice().reverse()),new Response(new Uint8Array(6))]){
  globalThis.fetch=async()=>response
  await assert.rejects(verifiedBytes('test',spec,cache,()=>{}))
  assert.equal(stored,undefined)
 }
 globalThis.fetch=async()=>{downloads++;return new Response(blob)}
 stored=new Response(new Uint8Array(4))
 for(let i=0;i<2;i++)assert.deepEqual(await verifiedBytes('test',spec,cache,()=>{}),blob)
 assert.equal(downloads,1)
}finally{globalThis.fetch=fetchOriginal}
assert.equal(hindiInitials('मेरा कोड AI ५७ है।'),'मेरा कोड ए आई ५७ है।')
assert.equal(hindiInitials('Shivam नहीं नहीं 55'),'Shivam नहीं नहीं 55')
console.log('WAV validation, review, stale jobs, incomplete voice files and cache integrity passed.')
