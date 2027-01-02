// Analysis is always mono at 16 kHz. Preserve the original uploaded file.
export function stereoAnalysis(left:Float32Array,right:Float32Array){
 const mix=new Float32Array(left.length)
 let l=0,r=0,sum=0
 for(let i=0;i<left.length;i++){
  const a=left[i],b=right[i]
  l+=a*a;r+=b*b;sum+=(a+b)**2
  mix[i]=(a+b)*.5
 }
 // Reversed microphone polarity can turn a perfectly audible stereo file into silence.
 return sum<.1*(l+r)?(l>=r?left:right).slice():mix
}

// 100 ms contains exact cycles of both mains frequencies and their harmonics.
// Fit only a persistent sinusoid. No noise gate, trimming or broad bass cut.
const block=1600
function stableTone(x:Float32Array,hz:number,power:number){
 const count=Math.floor(x.length/block)
 if(count<5)return
 const sine=Float64Array.from({length:block},(_,i)=>Math.sin(2*Math.PI*hz*i/16000))
 const cosine=Float64Array.from({length:block},(_,i)=>Math.cos(2*Math.PI*hz*i/16000))
 const projections=[]
 let s=0,c=0
 for(let k=0;k<count;k++){
  let a=0,b=0
  for(let i=0;i<block;i++){
   const v=x[k*block+i]
   a+=sine[i]*v;b+=cosine[i]*v
  }
  a*=2/block;b*=2/block
  projections.push({a,b});s+=a;c+=b
 }
 s/=count;c/=count
 const amplitude2=s*s+c*c
 if(amplitude2<Math.max(.002**2,.02*power))return
 const stable=projections.filter(({a,b})=>(a-s)**2+(b-c)**2<.25*amplitude2)
 if(stable.length<count*.75)return
 return Float32Array.from(sine,(v,i)=>v*s+cosine[i]*c)
}

export function recognitionInput(raw:Float32Array){
 let samples=raw,humHz=0,energy=0
 for(const v of raw)energy+=v*v
 const power=energy/raw.length
 for(const hz of [50,60]){
  const fundamental=stableTone(raw,hz,power)
  if(!fundamental)continue
  humHz=hz
  samples=raw.slice()
  for(const tone of [fundamental,stableTone(raw,2*hz,power),stableTone(raw,3*hz,power)]){
   if(tone)for(let i=0;i<samples.length;i++)samples[i]-=tone[i%block]
  }
  break
 }
 // Block only clear non-speech before downloading ASR. A soft or unvoiced
 // syllable in a dynamic recording must not be removed.
 let sum=0,squares=0,crossings=0,frame=0
 const levels=[]
 for(let i=0;i<samples.length;i++){
  const v=samples[i]
  sum+=v;squares+=v*v;frame+=v*v
  if(i&&v*samples[i-1]<0)crossings++
  if(i%320===319){levels.push(Math.sqrt(frame/320));frame=0}
 }
 const rms=Math.sqrt(Math.max(0,squares/samples.length-(sum/samples.length)**2))
 const hiss=levels.length>=40&&crossings>samples.length*.4&&Math.max(...levels)<1.35*Math.min(...levels)
 const reason=rms<.00015||hiss?'Only steady noise or silence detected. Check the microphone and record again, or type the words below.':''
 return {samples,humHz,reason}
}
