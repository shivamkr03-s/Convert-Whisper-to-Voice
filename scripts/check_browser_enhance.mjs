import assert from 'node:assert/strict'
import {readFileSync,readdirSync} from 'node:fs'
import {join} from 'node:path'
import {execFileSync} from 'node:child_process'
import {enhanceSpeech} from '../frontend/src/browser-enhance.ts'
const rate=16000
function cosine(a,b){
 let ab=0,aa=0,bb=0
 for(let i=0;i<a.length;i++){ab+=a[i]*b[i];aa+=a[i]**2;bb+=b[i]**2}
 return ab/Math.sqrt(aa*bb)
}
function peak(a){return a.reduce((m,v)=>Math.max(m,Math.abs(v)),0)}
function wav(x){
 const b=Buffer.alloc(44+x.length*2)
 b.write('RIFF');b.writeUInt32LE(b.length-8,4);b.write('WAVEfmt ',8);b.writeUInt32LE(16,16)
 b.writeUInt16LE(1,20);b.writeUInt16LE(1,22);b.writeUInt32LE(rate,24);b.writeUInt32LE(rate*2,28)
 b.writeUInt16LE(2,32);b.writeUInt16LE(16,34);b.write('data',36);b.writeUInt32LE(x.length*2,40)
 for(let i=0;i<x.length;i++)b.writeInt16LE(x[i],44+2*i)
 return b
}
let seed=19
function noise(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2147483648-1}
const x=new Int16Array(rate*3)
for(let i=0;i<x.length;i++){
 const t=i/rate
 if(t>.3&&t<1.1)x[i]=Math.round(6500*(.5*Math.sin(2*Math.PI*500*t)+.5*Math.sin(2*Math.PI*950*t))*(.8+.2*noise()))
 if(t>1.4&&t<2.5)x[i]=Math.round(2000*(i%2===0?1:-1)*(.55+.45*noise()))
}
assert.throws(()=>enhanceSpeech(new Int16Array(rate),true),/louder phrase/)
for(const denoise of [false,true]){
 const y=enhanceSpeech(x,denoise)
 assert.equal(x.length,y.length)
 assert.ok(peak(y)>0&&peak(y)<32767)
 assert.ok(cosine(x.subarray(rate*1.6,rate*2.4),y.subarray(rate*1.6,rate*2.4))>.92,'high-frequency consonant surrogate must remain similar')
 assert.equal(peak(y.subarray(0,rate*.15)),0,'silence must remain silent')
 assert.ok(peak(y.subarray(rate*2.9))<100,'no prolonged synthesized tail')
}
console.log('DSP content retention, exact duration, clipping and silence checks passed.')
// Optional evaluation against authorized, local licensed English whispers.
// No audio or file paths are written to the research report.
const corpus=process.argv[2]
if(corpus){
 globalThis.location={protocol:'file:'}
 const oldSource=execFileSync('git',['show','eef7ddaaebe3c5234383f2731b44d7d23ce798d6:frontend/src/portable.ts'],{encoding:'utf8'})
 // Node's native TS stripping handles the old module before importing.
 const {stripTypeScriptTypes}=await import('node:module')
 const old=await import('data:text/javascript;base64,'+Buffer.from(stripTypeScriptTypes(oldSource)).toString('base64'))
 const current=await import('../frontend/src/portable.ts')
 const values=[]
 function decode(b){
  let offset=12,fmt,data
  while(offset+8<=b.length){
   const name=b.toString('ascii',offset,offset+4),n=b.readUInt32LE(offset+4)
   if(name==='fmt ')fmt=b.subarray(offset+8,offset+8+n)
   if(name==='data')data=b.subarray(offset+8,offset+8+n)
   offset+=8+n+(n%2)
  }
  assert.equal(fmt.readUInt16LE(0),1);assert.equal(fmt.readUInt16LE(2),1);assert.equal(fmt.readUInt16LE(14),16)
  const step=fmt.readUInt32LE(4)/rate
  assert.ok(Number.isInteger(step)&&step>=1)
  const a=new Int16Array(Math.floor(data.length/2/step))
  for(let i=0;i<a.length;i++){let v=0;for(let j=0;j<step;j++)v+=data.readInt16LE(2*(i*step+j));a[i]=Math.round(v/step)}
  return a
 }
 for(const name of readdirSync(corpus).filter(n=>n.endsWith('_whisper.wav')).sort()){
  const a=decode(readFileSync(join(corpus,name)))
  const audio=wav(a).toString('base64')
  const k=current.local('audio/convert',{method:'dsp',audio,denoise:true},'POST')
  const result=current.local('jobs/'+k.id,null,'GET'),b=decode(Buffer.from(result.output,'base64')),newMs=result.seconds*1000
  assert.equal(a.length,b.length);assert.ok(peak(b)>0&&peak(b)<32767)
  const j=old.local('audio/convert',{method:'dsp',audio,denoise:true},'POST')
  const oldResult=old.local('jobs/'+j.id,null,'GET'),c=decode(Buffer.from(oldResult.output,'base64'))
  assert.equal(c.length,a.length)
  values.push({oldCos:cosine(a,c),newCos:cosine(a,b),oldMs:oldResult.seconds*1000,newMs,duration:a.length/rate})
 }
 const mean=k=>values.reduce((t,v)=>t+v[k],0)/values.length
 console.log(JSON.stringify({clips:values.length,totalInputSeconds:values.reduce((t,v)=>t+v.duration,0),oldMeanSourceCosine:mean('oldCos'),newMeanSourceCosine:mean('newCos'),oldMeanMs:mean('oldMs'),newMeanMs:mean('newMs'),exactDuration:values.length,validNonClipped:values.length},null,2))
}
