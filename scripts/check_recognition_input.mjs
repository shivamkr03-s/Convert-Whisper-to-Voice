import assert from 'node:assert/strict'
import {recognitionInput,stereoAnalysis} from '../frontend/src/recognition-input.ts'
import {recognitionWarning,recognizeSpeech,reviewDifferences,acceptDifference,RATE} from '../frontend/src/speech-quality.ts'

const wave=(fn,n=2*RATE+197)=>Float32Array.from({length:n},(_,i)=>fn(i,i/RATE))
const sin=(hz,t)=>Math.sin(2*Math.PI*hz*t)
const voice=wave((i,t)=>.02*sin(230,t)*(1+.4*sin(10,t))+.004*sin(3160,t))
const saved=voice.slice()
const inverted=voice.map(v=>-v)
assert.deepEqual(stereoAnalysis(voice,inverted),voice)
assert.deepEqual(stereoAnalysis(voice,voice),voice)
assert.deepEqual(stereoAnalysis(voice,voice.map(v=>v*.5)),voice.map(v=>v*.75))
assert.deepEqual(voice,saved)
assert.equal(recognitionInput(voice).samples,voice)
assert.equal(recognitionInput(voice.map(v=>v*.03)).reason,'')
assert.ok(recognitionInput(new Float32Array(RATE)).reason)
for(const hz of [50,60]){
 const buzz=wave((i,t)=>.09*sin(hz,t+.003)+.05*sin(2*hz,t))
 const noisy=voice.map((v,i)=>v+buzz[i])
 const source=noisy.slice()
 const {samples,humHz,reason}=recognitionInput(noisy)
 assert.equal(humHz,hz)
 assert.equal(reason,'')
 assert.equal(samples.length,voice.length)
 assert.ok(samples.every((v,i)=>Math.abs(v-voice[i])<1e-6))
 assert.deepEqual(noisy,source)
 assert.ok(recognitionInput(buzz).reason)
 const transient=wave((i,t)=>t<.5?.08*sin(hz,t):0)
 assert.equal(recognitionInput(transient).samples,transient)
}
const pitched=wave((i,t)=>.1*sin(100,t))
assert.equal(recognitionInput(pitched).samples,pitched)
let seed=74
const hiss=wave(()=>.01*((seed=Math.imul(1664525,seed)+1013904223>>>0)/2147483648-1))
assert.ok(recognitionInput(hiss).reason)
assert.equal(recognitionInput(hiss.map((x,i)=>x*(i<8000?.1:1))).reason,'')
assert.equal(recognitionWarning(voice,[{text:'123'}]),'')
const drafts=['समय ३.५ है।','समय ३ ५ है।']
let pass=0
const result=await recognizeSpeech(voice,async()=>[{text:drafts[pass++]}],true,undefined,{language:'hi',raw:voice,compare:true})
assert.equal(result.alternative,drafts[1])
const changes=reviewDifferences(...drafts)
assert.equal(changes.length,1)
assert.equal(acceptDifference(drafts[0],changes[0]),drafts[1])
console.log('Stereo polarity, stable hum, quiet tails, noise rejection and numeric draft comparison passed')

const {cacheAttempt,modelResponse}=await import('../frontend/src/recognizer-cache.ts')
assert.equal(await cacheAttempt(async()=>{throw Error('storage disabled')}),undefined)
assert.equal(await cacheAttempt(()=>new Promise(()=>{}),15),undefined)
assert.equal(await cacheAttempt(async()=>true),true)
const weights=new Uint8Array(2*1024*1024+55)
weights[0]=52;weights[1048576]=221;weights[weights.length-1]=9
const response=modelResponse(weights)
assert.equal(Number(response.headers.get('Content-Length')),weights.length)
assert.deepEqual(new Uint8Array(await response.arrayBuffer()),weights)
console.log('Cache timeout, rejection and byte-preserving streamed model storage passed')

const {markUnreadable,transcriptDownload,unsupportedSpeech}=await import('../frontend/src/speech-quality.ts')
const bad='\ud800\ud800\u{6092e}ारे यहाँ नहीं १५'
const marked='[…] यहाँ नहीं १५'
assert.equal(markUnreadable(bad),marked)
assert.equal(markUnreadable('फ़ोन ५ 📱 नहीं'), 'फ़ोन ५ 📱 नहीं')
assert.equal(unsupportedSpeech(marked),true)
assert.doesNotThrow(()=>transcriptDownload(bad))
assert.ok(decodeURIComponent(transcriptDownload('फ़ोन 📱')).endsWith('फ़ोन 📱'))
const reported=await recognizeSpeech(voice,async()=>[{text:bad}],false,undefined,{raw:voice,language:'hi'})
assert.equal(reported.text,marked)
assert.match(reported.warning,/fill in/)
assert.equal(acceptDifference(marked,reviewDifferences(marked,'हमारे यहाँ नहीं १५')[0]),'हमारे यहाँ नहीं १५')
console.log('Invalid decoder tokens are marked, downloadable and correctable without guessing')
