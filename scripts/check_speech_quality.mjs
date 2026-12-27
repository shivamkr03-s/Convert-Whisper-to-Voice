import assert from 'node:assert/strict'
import {planSpeechChunks,normalizeChunk,splitText,joinAudio,durationWarning,preserveDuration,matchDuration,durationMismatch,languageRuns,spokenDigits,synthesisBudgetWarning,inputSampleCount,RATE,joinSpeechParts,suspiciousTranscript,recognitionWarning,recognizeSpeech,conditionHindiWhisper} from '../frontend/src/speech-quality.ts'
const x=new Float32Array(9*RATE)
for(const [start,end,gain] of [[.2,2.7,.03],[3.15,5.8,.07],[6.35,8.6,.025]]){
 for(let i=Math.round(start*RATE);i<end*RATE;i++)x[i]=gain*Math.sin(i*.137)*(0.6+.4*Math.sin(i*.007))
}
const spans=planSpeechChunks(x)
assert.equal(spans.length,3)
assert.equal(spans[0].start,0);assert.equal(spans.at(-1).end,x.length)
for(let i=1;i<spans.length;i++)assert.equal(spans[i].start,spans[i-1].end)
assert.equal(planSpeechChunks(x,false).length,1)
const continuous=Float32Array.from({length:9*RATE},(_,i)=>Math.sin(i*.21)*.02)
assert.equal(planSpeechChunks(continuous).length,1)
const normalized=normalizeChunk(x)
assert.equal(normalized.length,x.length)
assert.ok(normalized.every(v=>Number.isFinite(v)&&Math.abs(v)<=1))
const phrase='नमस्ते मेरा नाम शिवम है। आज मौसम बहुत अच्छा है और मैं हिंदी में बोल रहा हूँ। '
const text=(phrase.repeat(5)).trim()
const chunks=splitText(text)
assert.ok(chunks.length>1);assert.equal(chunks.join(' '),text.replace(/\s+/gu,' '))
assert.ok(chunks.every(s=>s.length<=140))
assert.equal(joinAudio([new Float32Array(16000).fill(.1),new Float32Array(8000).fill(.2)],16000).length,26240)
assert.ok(durationWarning(8.69,4.19))
assert.equal(durationWarning(8.69,7),'')
const source=Float32Array.from({length:Math.round(4.19*RATE)},(_,i)=>.3*Math.sin(2*Math.PI*180*i/RATE))
const stretched=preserveDuration(source,RATE,8.69)
assert.equal(stretched.length,Math.round(8.69*RATE))
assert.ok(stretched.every(v=>Number.isFinite(v)&&Math.abs(v)<1))
let crossings=0
for(let i=1;i<stretched.length;i++)if(stretched[i-1]<0&&stretched[i]>=0)crossings++
assert.ok(Math.abs(crossings/8.69-180)<12, 'Pitch drifted while stretching')
assert.strictEqual(preserveDuration(source,RATE,3),source)
const mixed=languageRuns('मैंने engineering college से पढ़ाई की।','hi')
assert.deepEqual(mixed,[{language:'hi',text:'मैंने'},{language:'en',text:'engineering college'},{language:'hi',text:'से पढ़ाई की।'}])
assert.equal(languageRuns('I study computer science.','en').length,1)
assert.equal(spokenDigits('मेरे ७९ रुपए','hi'),'मेरे सात नौ रुपए')
assert.equal(spokenDigits('code 2027','en'),'code two zero two seven')
for(const count of [499,500,501,1500]){
 const tail=' FINAL_END'
 const full='word '.repeat(Math.ceil((count-tail.length)/5)).slice(0,count-tail.length).trimEnd().padEnd(count-tail.length,'x')+tail
 assert.equal(full.length,count)
 assert.equal(synthesisBudgetWarning(full,true),'')
 assert.equal(synthesisBudgetWarning(full,false),'')
 assert.ok(splitText(full).join(' ').endsWith('FINAL_END'))
}
const huge='a'.repeat(4001)
assert.equal(synthesisBudgetWarning(huge,true),'')
assert.ok(synthesisBudgetWarning(huge,false).includes('preserved in full'))
assert.equal(inputSampleCount(29.8),476800)
assert.equal(inputSampleCount(30),480000)
assert.throws(()=>inputSampleCount(30.01))
console.log('Pause-aware coverage, gain, transcript partition, waveform assembly and duration-warning regression tests passed')


// Regression for the reported 8.69 -> 21.82s mismatch: exact duration in both directions.
const longSeconds=21.82,targetSeconds=8.69
const long=Float32Array.from({length:Math.round(longSeconds*RATE)},(_,i)=>.25*Math.sin(2*Math.PI*(i>(longSeconds-.8)*RATE?310:180)*i/RATE))
const matched=matchDuration(long,RATE,targetSeconds)
assert.equal(matched.length,Math.round(targetSeconds*RATE))
assert.ok(matched.every(v=>Number.isFinite(v)&&Math.abs(v)<=1))
const countCross=(signal,start,end)=>{let n=0;for(let i=start+1;i<end;i++)if(signal[i-1]<0&&signal[i]>=0)n++;return n/((end-start)/RATE)}
assert.ok(Math.abs(countCross(matched,RATE,2*RATE)-180)<20,'Compression changed pitch')
assert.ok(Math.abs(countCross(matched,matched.length-Math.round(.13*RATE),matched.length)-310)<45,'Final speech marker lost')
assert.equal(matchDuration(source,RATE,8.69).length,Math.round(8.69*RATE))
assert.equal(matchDuration(long,RATE,0),long)
assert.match(durationMismatch(8.69,21.82),/longer/)
assert.match(durationMismatch(8.69,4.19),/shorter/)
assert.equal(durationMismatch(8.69,8.69),'')
console.log('Bidirectional exact-duration regression passed; pitch and final marker retained')

const partA=new Float32Array(RATE).map((_,i)=>i>1600&&i<14400?.03*Math.sin(i*.13):0)
const partB=new Float32Array(RATE).map((_,i)=>i>1600&&i<14400?.2*Math.sin(i*.17):0)
const stitched=joinSpeechParts([partA,partB],RATE)
assert.ok(stitched.length>=25600&&stitched.length<2*RATE+1000)
assert.ok(stitched.every(v=>Number.isFinite(v)&&Math.abs(v)<=1))
assert.equal(stitched[0],0);assert.equal(stitched.at(-1),0)
assert.ok(suspiciousTranscript('hello there hello there hello there'))
assert.ok(suspiciousTranscript('\u0928\u092e\u0938\u094d\u0924\u0947 \u0928\u092e\u0938\u094d\u0924\u0947 \u0928\u092e\u0938\u094d\u0924\u0947'))
assert.equal(suspiciousTranscript('I am practicing Hindi today'),'')
console.log('Continuity and repeated-word safeguards passed')

const normalText='one two three four five six seven eight nine ten eleven twelve'
let calls=0
let decoded=await recognizeSpeech(x,async samples=>{
 calls++;assert.equal(samples.length,x.length);return [{text:normalText,timeStart:0,timeEnd:9000}]
})
assert.equal(calls,1,'Normal paused speech must take one complete-context pass')
assert.equal(decoded.parts,1);assert.equal(decoded.warning,'')
assert.ok(recognitionWarning(x,[{text:normalText,timeStart:0,timeEnd:2200}]).includes('outside'))
assert.ok(recognitionWarning(x,[{text:'[BLANK_AUDIO]'}]).includes('No words'))
assert.ok(recognitionWarning(x,[{text:'yes yes yes'}]).includes('Repeated'))
calls=0
decoded=await recognizeSpeech(x,async samples=>{
 calls++
 if(calls===1)return [{text:'one one one',timeStart:0,timeEnd:9000}]
 return [{text:['one two three four','five six seven eight','nine ten eleven twelve'][calls-2],timeStart:0,timeEnd:samples.length/RATE*1000}]
})
assert.equal(calls,4,'Retry must be bounded to 3 pause-aware calls')
assert.equal(decoded.text,normalText)
assert.match(decoded.warning,/Review/)
calls=0
decoded=await recognizeSpeech(x,async samples=>{calls++;return [{text:'one one one',timeStart:0,timeEnd:9000}]},false)
assert.equal(calls,1);assert.ok(decoded.warning)
console.log('Adaptive full-context recognition, bounded retry, timestamp/non-speech review safeguards passed')

const whispered=Float32Array.from({length:RATE},(_,i)=>.01*Math.sin(2*Math.PI*400*i/RATE)+.01*Math.sin(2*Math.PI*3500*i/RATE))
const copy=whispered.slice()
const conditioned=conditionHindiWhisper(whispered)
assert.equal(conditioned.length,whispered.length)
assert.deepEqual(whispered,copy,'recognition preprocessing must not change source audio')
assert.ok(conditioned.every(Number.isFinite))
assert.ok(conditionHindiWhisper(new Float32Array(RATE)).every(v=>v===0))
assert.ok(normalizeChunk(conditioned).every(v=>Number.isFinite(v)&&Math.abs(v)<=.921))
console.log('Hindi recognition spectral preconditioning regression passed')
