import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {finishWav,tones} from '../frontend/src/output-tone.ts'
import {recognizeSpeech,languageRuns,RATE} from '../frontend/src/speech-quality.ts'

const input=readFileSync(new URL('../sample_audio/synthetic-noise.wav',import.meta.url)).toString('base64')
const original=finishWav(input,'Original',1)
assert.equal(original.audio,input)
for(const tone of tones){
 for(const speed of [.85,1,1.15]){
  const clip=finishWav(input,tone,speed)
  const bytes=Buffer.from(clip.audio,'base64')
  assert.equal(bytes.readUInt32LE(4),bytes.length-8)
  assert.equal(bytes.readUInt32LE(40),bytes.length-44)
  assert.ok(Math.abs(clip.seconds-original.seconds/speed)<1/RATE)
  let peak=0
  for(let i=44;i<bytes.length;i+=2)peak=Math.max(peak,Math.abs(bytes.readInt16LE(i)))
  assert.ok(peak>0&&peak<=32767)
  if(tone!=='Original')assert.ok(peak<32767)
 }
}
assert.notEqual(finishWav(input,'Clear',1).audio,finishWav(input,'Warm',1).audio)
assert.throws(()=>finishWav(input,'Natural',0))
assert.deepEqual(languageRuns('नमस्ते world।','hi'),[{language:'hi',text:'नमस्ते'},{language:'en',text:'world।'}])
const x=Float32Array.from({length:RATE},(_,i)=>.025*Math.sin(.07*i))
async function recognize(lines,compare=false,careful=true){
 const remaining=[...lines]
 const out=await recognizeSpeech(x,async audio=>{
  assert.ok(audio.length>=x.length)
  assert.ok(remaining.length)
  return [{text:remaining.shift()}]
 },careful,undefined,{raw:x,compare,language:'hi'})
 assert.equal(remaining.length,0)
 return out
}
const retry=await recognize(['[BLANK_AUDIO]','आज बारिश है'])
assert.equal(retry.text,'आज बारिश है')
assert.match(retry.warning,/Review/)
const diff=await recognize(['आज बारिश है','कल बारिश है'],true)
assert.equal(diff.text,'आज बारिश है')
assert.equal(diff.alternative,'कल बारिश है')
assert.match(diff.warning,/differ/)
assert.equal((await recognize(['मैं घर गया।','मैं घर गया'],true)).warning,'')
assert.equal((await recognize(['घर घर घर'],false,false)).parts,1)
assert.equal((await recognize(['hello','नमस्ते'])).text,'नमस्ते')
console.log('Passed WAV tone, speed, silence-marker recovery, script and two-reading tests')
assert.equal((await recognize(['�स्ते','नमस्ते'])).text,'नमस्ते')
let passes=0
const preserved=await recognizeSpeech(x,async()=>{
 if(++passes===2)throw Error('Timeout')
 return [{text:'नमस्ते'}]
},true,undefined,{raw:x,compare:true})
assert.equal(preserved.text,'नमस्ते')
assert.match(preserved.warning,/failed/)
