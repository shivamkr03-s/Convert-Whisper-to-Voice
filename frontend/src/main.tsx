import {createRoot} from 'react-dom/client'
import {useState,useEffect,useRef,useMemo} from 'react'
import {motion} from 'framer-motion'
import {AudioLines,ArrowRight,ChartNoAxesCombined,Database,History,Mic,Sun,Moon,BookOpen,SlidersHorizontal,ShieldCheck,WandSparkles,Headphones,Activity,Languages,ArrowUpRight} from 'lucide-react'
import {api,Input,Player,src,type Clip,type T} from './audio'
import {names,experimentalNames,Analysis,History as Archive,Recorder,Models,About} from './pages'
import {portable,browserNeural} from './portable'
import {BrowserDataset} from './BrowserDataset'
import pilotBenchmark from './pilot-benchmark.json'
import {residualKeys,gpuLabel,isResidual,localMethodUrl,selectInitialMethod,localMethodGroups} from './method-catalog'
import {hindiInitials,reviewDifferences,acceptDifference,transcriptDownload} from './speech-quality'
import {finishWav,tones,type Tone} from './output-tone'
import './style.css'

const nav=[['Voice converter','आवाज़ बदलें',AudioLines],['Audio analysis','विश्लेषण',Activity],['Dataset studio','डेटासेट',Database],['Performance','प्रदर्शन',ChartNoAxesCombined],['History','इतिहास',History],['Research','शोध',BookOpen]] as const
function Ribbon(){
 return <svg className="ribbon" aria-hidden viewBox="0 0 640 220" preserveAspectRatio="none">
 <defs><linearGradient id="sound"><stop stopColor="#3384ff" stopOpacity="0"/><stop offset=".28" stopColor="#379aff"/><stop offset=".56" stopColor="#7862ff"/><stop offset=".79" stopColor="#c290ff"/><stop offset="1" stopColor="#675cea" stopOpacity=".2"/></linearGradient></defs>
 {Array.from({length:54},(_,i)=>{
 const f=i/53
 const pts=Array.from({length:201},(_,j)=>{
 const x=j/200
 const y=111+Math.sin(x*16+f*3.4)*Math.exp(-((x-.63)**2)*11)*(35+50*f)+Math.cos(23*x-2*f)*18
 return [640*x,y].join(',')}).join(' ')
 return <polyline key={i} points={pts} fill="none" stroke="url(#sound)" strokeWidth=".95" opacity={.27+.5*Math.pow(Math.cos(f*6),8)}/>})}</svg>
}

function App(){
 const [hi,hindi]=useState(false),[light,theme]=useState(false),[page,go]=useState(0),[status,system]=useState<any>()
 const [a,input]=useState<Clip>(),[master,output]=useState<Clip>(),[method,choose]=useState(()=>browserNeural&&navigator.onLine&&typeof SharedArrayBuffer!=='undefined'&&!window.matchMedia('(max-width: 700px)').matches?'regen':'dsp'),[trans,text]=useState(''),[elapsed,seconds]=useState(0)
 const [busy,stage]=useState(''),[error,err]=useState(''),[warning,setWarning]=useState(''),[careful,setCareful]=useState(true),[keepDuration,setKeepDuration]=useState(false),[noise,reduce]=useState(true),[save,keep]=useState(false)
 const [quick,auto]=useState(false),[language,setLanguage]=useState<'hi'|'en'>('hi'),current=useRef(0)
 const [localChoice,chooseLocal]=useState(''),[reviewFirst,setReviewFirst]=useState(true),[modelPrep,setModelPrep]=useState(''),[prepReady,setPrepReady]=useState(false)
 const [tone,setTone]=useState<Tone>('Natural'),[speed,setSpeed]=useState(1)
 const [small,setSmall]=useState(false),[compare,setCompare]=useState(false),[alternative,setAlternative]=useState(''),[previous,setPrevious]=useState('')
 const b=useMemo(()=>master&&({...finishWav(master.audio,tone,speed),name:master.name.replace(/\.wav$/i,'')+'-'+tone+'-'+speed+'x.wav'}),[master,tone,speed])
 const activeJob=useRef(''),prepVersion=useRef(0)
 const [preparing,setPreparing]=useState(false)
 const [cacheNote,setCacheNote]=useState('')
 const [otherSource,setOtherSource]=useState('')
 const [readWith,setReadWith]=useState('')
 const recognitionKey=[language,small,careful,compare].join('/')
 const changedSettings=!!a&&!!trans.trim()&&!!readWith&&readWith!==recognitionKey
 const differences=useMemo(()=>alternative?reviewDifferences(trans,alternative):[],[trans,alternative])
 const reviewAudio=useMemo(()=>a?src(a):undefined,[a])
 const useDraft=method==='regen'&&!!trans.trim()
 const needsCorrection=useDraft&&trans.includes('[…]')
 const expanded=language==='hi'&&useDraft?hindiInitials(trans):trans
 const mixed=useDraft&&/[A-Za-z]/.test(trans)&&/[अ-ह]/u.test(trans)
 const initial=useRef(false),[gpuMetrics,setGpuMetrics]=useState<Record<string,any>>({})
 const t:T=(x,y)=>hi?y:x
 const groups=localMethodGroups(status?.models)
 const requested=new URLSearchParams(location.search).get('method')
 const localMissing=!portable&&!!requested&&isResidual(requested)&&status&&!status.models[requested]
 async function refreshStatus(){
   try{const result=await api('system/status');system(result);err(prev=>prev.startsWith('Local API disconnected')?'':prev)
     if(!portable&&!initial.current){initial.current=true;choose(selectInitialMethod(location.search,result.models))}
     if(!portable){void api('model/metrics').then(setGpuMetrics).catch(()=>{})}
   }catch(e){if(!portable)system(undefined);err('Local API disconnected. Start Start-Research-Pilot.bat and refresh.')}
 }
 useEffect(()=>{void refreshStatus();if(portable)return;const timer=setInterval(()=>void refreshStatus(),15000);return()=>clearInterval(timer)},[])
 useEffect(()=>{document.documentElement.lang=hi?'hi':'en';document.body.className=light?'light':''},[hi,light])
 function stopPreparation(){
  prepVersion.current++
  setModelPrep('');setPrepReady(false);setPreparing(false);setCacheNote('')
  if(browserNeural)void import('./neural').then(n=>n.cancelSpeech()).catch(()=>{})
 }
 function cancelSpeech(){
  current.current++;stage('');stopPreparation()
  if(activeJob.current)void api('jobs/'+activeJob.current,undefined,'DELETE').catch(()=>{})
  activeJob.current=''
 }
 function reset(c?:Clip,keepDraft=false){
  if(browserNeural&&(busy||preparing))cancelSpeech()
  current.current++;input(c);output(undefined)
  if(!keepDraft){text('');setAlternative('');setOtherSource('');setPrevious('');setReadWith('')}
  seconds(0);err('');setWarning('');stage('')
 }
 async function prepareModel(){
  const v=++prepVersion.current
  setPreparing(true);setPrepReady(false);setModelPrep('Checking browser cache')
  try{
   const n=await import('./neural')
   if(v!==prepVersion.current)return
   const ok=await n.prepareSpeech(language,s=>{if(v===prepVersion.current){
    setModelPrep(s)
    if(/cached|recognizer ready|cache unavailable/i.test(s))setCacheNote(s)
   }},small)
   if(v!==prepVersion.current)return
   setPrepReady(ok);setModelPrep(ok?'Recognizer ready. Idle models are released after 150 seconds.':'Could not prepare recognizer. Check your connection and retry.')
  }catch{if(v===prepVersion.current)setModelPrep('Model unavailable. Check your connection and retry.')}
  finally{if(v===prepVersion.current)setPreparing(false)}
 }
 async function convert(clip?:Clip,corrected?:string,reviewOnly=false,crossCheck=false){
  const token=++current.current
  if(preparing)return
  if(browserNeural&&method==='regen')setPrepReady(false)
  stage('Queued');err('');setWarning('');output(undefined);seconds(0)
  if(!corrected&&clip!==a)setAlternative('')
  if(crossCheck)setCacheNote('')
  const retry=method==='regen'&&!!trans.trim()&&!corrected&&clip===a&&reviewOnly
  const checkAgain=browserNeural&&retry&&!changedSettings&&!!readWith&&!crossCheck
  const modelSmall=crossCheck?!small:small
  const source=language==='en'?'English':modelSmall?'Hindi Small':'Compact Hindi'
  try{
   const r=await api('audio/convert',{audio:clip?.audio,method,denoise:noise,save,language,transcript:corrected,careful,compare:compare&&!crossCheck,recheck:checkAgain,small:modelSmall,reviewOnly,keepDuration:keepDuration&&method!=='dsp'})
   if(current.current!==token){if(portable)void api('jobs/'+r.id,undefined,'DELETE');return}
   activeJob.current=r.id
   while(current.current===token){
    if(!portable||method!=='dsp')await new Promise(resolve=>setTimeout(resolve,250))
    if(token!==current.current)return
    const j=await api('jobs/'+r.id)
    if(token!==current.current)return
    if(method==='regen'&&j.transcript&&!retry&&!corrected){text(j.transcript);setReadWith(recognitionKey)}
    if(j.stage==='Error'){void api('jobs/'+r.id,undefined,'DELETE').catch(()=>{});throw Error(j.error)}
    if(j.stage==='Done'){
     if(browserNeural&&method==='regen'){setModelPrep('');setPrepReady(false)}
     if(j.output)output({audio:j.output,name:'SwarAI-'+method+'.wav',seconds:(atob(j.output).length-44)/(2*j.rate),rate:j.rate})
     setWarning(j.warning||'')
     if(retry&&browserNeural){
      // A second recognizer may disagree even on a name or a single negative.
      // Treat every new reading as a suggestion, including after settings changes.
      const candidate=[j.transcript,j.alternative].find(v=>v?.trim()&&v.trim()!==trans.trim())
      if(!crossCheck)setReadWith(recognitionKey)
      setAlternative(candidate||'');setOtherSource(source)
      setWarning([j.warning,candidate?'Your draft is unchanged. Compare the other reading below.':source+' agrees with this draft. Check names, numbers and negatives against the recording.'].filter(Boolean).join(' '))
     }else if(method==='regen'&&!corrected){
      if(retry&&j.transcript&&j.transcript!==trans)setPrevious(trans)
      if(j.transcript)setReadWith(recognitionKey)
      text(j.transcript||(retry?trans:''))
      setOtherSource('');setAlternative(j.alternative||'')
     }
     seconds(j.seconds)
     if(j.output||reviewOnly)requestAnimationFrame(()=>token===current.current&&document.querySelector(j.output?'.output-panel':'.review-card')?.scrollIntoView({block:'nearest',behavior:'smooth'}))
     void api('jobs/'+r.id,undefined,'DELETE').catch(()=>{})
     break
    }
    if(browserNeural&&!crossCheck&&/cached|recognizer ready|cache unavailable/i.test(j.stage))setCacheNote(j.stage)
    stage(j.stage)
   }
  }catch(e){if(token===current.current)err(String(e).replace(/^(Error: )+/,'').replace('Initializing: TypeError: Failed to fetch dynamically imported module:', 'Voice runtime unavailable. Check internet access and retry.'))}finally{if(token===current.current){activeJob.current='';stage('')}}
 }
 function select(m:string){
  if(preparing||prepReady)stopPreparation()
  if(m.startsWith('gpu:')){chooseLocal(m.slice(4));auto(false);return}
  chooseLocal('')
  if(method===m)return
  reset(a,true);choose(m)
 }
 function editTranscript(value:string){
  text(value);output(undefined);seconds(0);err('');setWarning('')
 }
 const companion='https://github.com/shivamkr03-s/Convert-Whisper-to-Voice/blob/main/docs/MobileGPUCompanion.md'
 const selectValue=localChoice?'gpu:'+localChoice:method
 const showReview=(method==='regen'&&!localChoice&&(browserNeural||!portable))
 const methodOption=(k:string,label?:string)=><option key={k} value={k}>{label||names[k]||experimentalNames[k]}</option>
 const localLink=localMethodUrl(localChoice||undefined)
 const chosenGPU=localChoice||method
 const progressLabel=busy||modelPrep
 const percent=progressLabel.match(/(\d+)%/)?.[1]
 const stageStep=b?3:trans?2:a?2:1
 const devicePhone=browserNeural&&/Android|iPhone|iPad|iPod/i.test(navigator.userAgent)
 const hostedModes=portable&&browserNeural
 const studio=<>
 <div className="hero"><Ribbon/><div className="hero-copy"><div className="eyebrow"><span className="live-dot"/> SWARAI / AUDIO STUDIO</div><h1>{t('Whisper in.','फुसफुसाहट से')} <span>{t('Voice out.','आवाज़ तक।')}</span></h1><p>{t('Turn quiet speech into listenable audio, right on your device.','अपनी धीमी आवाज़ को सुनने योग्य ऑडियो में बदलें, अपने डिवाइस पर।')}</p><div className="hero-pills"><span className="pill"><ShieldCheck/>Local &amp; private</span><span className="pill"><Activity/>Up to 30 seconds</span><span className="pill good">{portable?'No laptop needed':'GPU workspace'}</span></div></div><div className="hero-mark" aria-hidden><AudioLines/><span>VOICE RESTORATION</span></div></div>
 <div className="flow-steps" aria-label="Conversion steps">{[['01','Record / upload','Your original whisper'],['02','Review / convert','Choose a model'],['03','Listen / save','Compare both clips']].map(([n,title,sub],i)=><div key={n} className={'flow-step '+(stageStep>i+1?'done':stageStep===i+1?'current':'')}><span className="step-num">{stageStep>i+1?'✓':n}</span><div><b>{title}</b><small>{sub}</small></div></div>)}</div>
 <div className="converter-layout"><div className="columns studio">
 <section className="input-panel"><div className="row"><h2><Mic/>{t('Original whisper','मूल फुसफुसाहट')}</h2><small className="tag">{language==='en'?'English':'हिन्दी'}</small></div>
 <Input key={(a?.name||'empty')+method+language+localChoice} t={t} clip={a} change={c=>{reset(c);if(c&&quick&&!localChoice&&!preparing)void convert(c,undefined,showReview&&reviewFirst)}}/></section>
 <section className="output-panel"><div className="row"><h2><Headphones/>{t('Generated audio','निर्मित ऑडियो')}</h2><small className="tag">{b?b.seconds.toFixed(2)+' s audio · '+elapsed.toFixed(1)+' s processing':t('Output','आउटपुट')}</small></div>
 {b?<><Player key={b.name} t={t} clip={b} remove={()=>{output(undefined);seconds(0)}}/><div className="row wrap output-actions"><small>{tone} · {speed}× · WAV</small>
 <button className="link" onClick={()=>{chooseLocal('');requestAnimationFrame(()=>document.getElementById('tone')?.focus())}}>Adjust tone</button></div>{b.rate===16000&&b.seconds>=.35&&b.seconds<=30&&<button className='link' onClick={()=>{reset(b);setTone('Original');setSpeed(1)}}>Use output as input</button>}</>:<div className={'out '+(busy?'running':'')}>
 <div className="bars">{Array.from({length:35},(_,i)=><i key={i} style={{height:5+Math.pow(Math.sin(i*.26),2)*Math.pow(Math.sin(i*.052),2)*(35+41*Math.abs(Math.sin(12*i))),animationDelay:i*.04+'s'}}/>)}</div>
 <strong>{busy?busy:trans&&showReview?'Review transcript, then generate audio':warning&&trans?'Review transcript before generating':busy||t('Waiting for conversion','रूपांतरण की प्रतीक्षा')}</strong><small>{t('Play and download your result here','यहाँ सुनें और डाउनलोड करें')}</small></div>}</section></div>
 {a?.clipped&&<p className="alert-box" role="status">The source reaches full scale. If it sounds distorted, record again farther from the microphone.</p>}
 {a&&<div className="metric-strip" aria-label="Audio comparison"><div className="metric-box"><small>Input duration</small><b>{a.seconds.toFixed(2)} s</b></div><div className="metric-box"><small>Output duration</small><b>{b?b.seconds.toFixed(2)+' s':'—'}</b></div><div className="metric-box"><small>Duration match</small><b className={b&&Math.abs(b.seconds-a.seconds)<.05?'good':b?'warn':''}>{b?(Math.abs(b.seconds-a.seconds)<.05?'Matched':(b.seconds/a.seconds).toFixed(2)+'×'):'—'}</b></div><div className="metric-box"><small>Processing time</small><b>{elapsed?elapsed.toFixed(1)+' s':'—'}</b></div></div>}
 {browserNeural&&method==='regen'&&!localChoice&&<div className="progress-panel" aria-live="polite"><div className="row wrap"><strong>{busy?'AI processing':language==='en'?'English · 57 MiB':small?'Hindi Small · 181 MiB':'Compact Hindi · 78 MiB'}</strong>{busy||preparing?<button type="button" className="btn" onClick={cancelSpeech}>Cancel</button>:<button className="btn" onClick={prepareModel}>{prepReady?'Check model':'Prepare model'}</button>}</div><p>{progressLabel||'First use downloads the selected recognizer and about 37 MiB per voice. You can prepare it now or transcribe directly.'}</p>{cacheNote&&!busy&&!preparing&&<small>{cacheNote}</small>}{(busy||preparing)&&<div className="progress-rail" role="progressbar" aria-label="Model loading" aria-valuenow={percent?Number(percent):undefined}><div className={'progress-fill '+(percent?'':'indeterminate')} style={percent?{width:percent+'%'}:undefined}/></div>}</div>}
 <section className="controls"><div className="row wrap"><h2><SlidersHorizontal/>{t('Conversion settings','कन्वर्ज़न सेटिंग्स')}</h2><small>{t('Input','इनपुट')} · WAV, MP3, M4A, FLAC, OGG, WebM</small></div>
 {hostedModes&&<div className="local-mode-heading"><div><div className="eyebrow">ON-DEVICE MODES</div><b>Choose how to restore your audio</b></div><span className="pill good"><ShieldCheck/>No laptop</span></div>}
 <div className={'settings '+(hostedModes?'hosted-settings':'')}><div>{!hostedModes&&<label htmlFor="method">{t('Method','विधि')}</label>}
 {hostedModes?<div className="mode-picker" role="group" aria-label="Conversion method"><button type="button" className={'mode-choice '+(method==='dsp'&&!localChoice?'selected':'')} aria-pressed={method==='dsp'&&!localChoice} disabled={!!busy} onClick={()=>select('dsp')}><span className="mode-symbol instant"><AudioLines/></span><span className="mode-copy"><span className="mode-title">Instant enhancement <span className="mode-badge">DSP</span></span><small>Preserves the original speech signal. No model download; added voicing is synthetic, not exact voice recovery.</small></span><span className="choice-indicator"/></button><button type="button" className={'mode-choice '+(method==='regen'&&!localChoice?'selected':'')} aria-pressed={method==='regen'&&!localChoice} disabled={!!busy} onClick={()=>select('regen')}><span className="mode-symbol neural"><WandSparkles/></span><span className="mode-copy"><span className="mode-title">AI voice regeneration <span className="mode-badge">ASR-TTS</span></span><small>Recognizes Hindi or English words and creates a new voice. First use loads models; check uncertain text.</small></span><span className="choice-indicator"/></button></div>:<select id="method" disabled={!!busy||(!portable&&!status)} value={selectValue} onChange={e=>select(e.target.value)}>
 {portable?<>{methodOption('dsp','Instant speech-preserving enhancement (DSP)')}</>:<>
 <optgroup label="Ready to convert">{groups.standard.map(k=>methodOption(k,k==='regen'?(status?.models.tts_en?'Hindi ASR + reviewed Hindi/English TTS':'Hindi ASR + reviewed Hindi TTS'):undefined))}{groups.residual.map(k=>methodOption(k,(isResidual(k)?gpuLabel[k]:k)+' · residual research pilot'))}{groups.real.map(k=>methodOption(k,names[k]+' · real-pair validated'))}</optgroup>
 {groups.legacy.length>0&&<optgroup label="Legacy synthetic comparisons">{groups.legacy.map(k=>methodOption(k))}</optgroup>}</>}
 </select>}
 {hostedModes&&<div className="pilot-select"><label htmlFor="pilot">Laptop GPU methods <small>Optional</small></label>
 <select id="pilot" value={localChoice} disabled={!!busy} onChange={e=>select(e.target.value?'gpu:'+e.target.value:method)}>
 <option value="">Use browser mode above</option>
 {residualKeys.map(k=><option key={k} value={k}>{gpuLabel[k]}</option>)}</select>
 {localChoice&&<small className="block mt-2">{devicePhone?'Open your private companion and select the same method.':'Start the research pilot on this laptop, then upload your clip in the local workspace.'} Trained on synthetic pairs. Your recording stays here.</small>}</div>}
 {showReview&&<><label className="mt-2"><input type="checkbox" checked={reviewFirst} disabled={!!busy} onChange={e=>setReviewFirst(e.target.checked)}/> Review words before generating</label>{browserNeural&&<><label htmlFor="speech-language">Speech language</label><select id="speech-language" value={language} disabled={!!busy} onChange={e=>{setLanguage(e.target.value==='en'?'en':'hi');setSmall(false);setCacheNote('');stopPreparation();output(undefined);seconds(0);err('');setWarning('')}}><option value="hi">Hindi</option><option value="en">English</option></select></>} {browserNeural&&language==='hi'&&<>
 <label htmlFor="asr-model">Hindi recognizer</label>
 <select id="asr-model" disabled={!!busy} value={small?'small':'base'} onChange={e=>{stopPreparation();setSmall(e.target.value==='small');setCacheNote('')}}>
 <option value="base">Compact · 78 MiB</option>
 <option value="small">Hindi Small · 181 MiB</option></select>
 {small&&<small className="block mt-2">Optional second model. It can take several minutes. Select Compact for faster results. Downloads when you transcribe.</small>}</>}
 <label htmlFor="recognition-quality">Recognition mode</label><select id="recognition-quality" disabled={!!busy} value={compare?'compare':careful?'careful':'fast'} onChange={e=>{setCareful(e.target.value!=='fast');setCompare(e.target.value==='compare')}}><option value="careful">{browserNeural&&!small&&language==='hi'?"Adaptive · Hindi enhancement + retry":"Adaptive · retry if uncertain"}</option>{browserNeural&&<option value="compare">Compare · two readings</option>}<option value="fast">Fast · one pass</option></select></>}</div>
 {!localChoice&&<div className="output-controls">
 <div className="row"><b>Generated audio</b><button type="button" className="link" disabled={!!busy} onClick={()=>{setTone('Original');setSpeed(1)}}>Bypass</button></div>
 <label htmlFor="tone">Voice tone</label><select id="tone" value={tone} disabled={!!busy} onChange={e=>setTone(e.target.value as Tone)}>{tones.map(v=><option key={v} value={v}>{v==='Original'?'Original output · no EQ':v}</option>)}</select>
 <label htmlFor="pace">Speaking speed</label>
 <select id="pace" disabled={!!busy||(method!=='dsp'&&keepDuration)} value={speed} onChange={e=>setSpeed(+e.target.value)}>{[.85,.9,.95,1,1.05,1.1,1.15].map(n=><option key={n} value={n}>{n}×{n===1?' · Normal':''}</option>)}</select>
 <small>Tone and speed apply to playback and WAV download. Change either without running the model again.</small>
 {method!=='regen'&&<label><input type="checkbox" disabled={!!busy} checked={noise} onChange={e=>reduce(e.target.checked)}/>{t('Noise reduction','शोर कम करें')}</label>}
 {method!=='dsp'&&<label><input type="checkbox" checked={keepDuration} disabled={!!busy} onChange={e=>{setKeepDuration(e.target.checked);setSpeed(1)}}/>Match input duration on conversion</label>}
 {!portable&&<label><input type="checkbox" disabled={!!busy} checked={save} onChange={e=>keep(e.target.checked)}/>Save original output to history</label>}</div>}
  {localChoice?(devicePhone?<a className="btn primary" href={companion} target="_blank" rel="noopener noreferrer">Private GPU setup <ArrowUpRight/></a>:<a className="btn primary" href={localLink} target="_blank" rel="noopener noreferrer">Open {isResidual(localChoice)?gpuLabel[localChoice]:'GPU'} locally <ArrowUpRight/></a>):<button className="btn primary convert-action" disabled={(needsCorrection&&!changedSettings)||(!a&&!useDraft)||!!busy||preparing||!status?.models[method]} onClick={()=>changedSettings&&showReview?convert(a,undefined,true):useDraft?convert(a,trans):convert(a,undefined,showReview&&reviewFirst)}><WandSparkles/>{busy||(changedSettings&&showReview?'Transcribe with new settings':useDraft?'Generate reviewed text':showReview&&reviewFirst?'Transcribe & review':t('Convert audio','आवाज़ बदलें'))}<ArrowRight/></button>}</div>
 <div className="row wrap notice"><small>{localChoice?'GPU conversion opens a private local workspace; no recording is sent from this page.':method==='dsp'?t('Instant DSP enhancement. Original speech is retained; added pitch is synthetic and may sound different.','DSP प्रयोग · कृत्रिम पिच जोड़ता है। AI के लिए प्रशिक्षित मॉडल चाहिए।'):method.endsWith('_exp')?'Synthetic research pilot: evaluated on simulated whispers only. Real-whisper quality and speaker identity are unverified.':method==='regen'?t('AI regeneration · Voice and words may change.','AI पुनर्निर्माण · आवाज़ और शब्द बदल सकते हैं।'):t('Experimental AI · Identity may change.','प्रायोगिक AI · आवाज़ बदल सकती है।')}</small>
 <label><input type="checkbox" checked={quick} disabled={!!localChoice||!!busy} onChange={e=>auto(e.target.checked)}/>{t('Auto-convert next clip','अगली क्लिप स्वतः बदलें')}</label></div></section>

 <div className="conversion-alerts">
{error&&<div role="alert" className="alert-box">{error}{browserNeural&&method==='regen'&&<button className="btn mt-2" onClick={()=>select('dsp')}>Try instant enhancement (no download)</button>}</div>}
 {warning&&<div role="status" className="alert-box">{warning}</div>}</div>
 {showReview&&<section className="review-card"><div className="row wrap"><h2><BookOpen/>Review or generate transcript</h2><small className="pill">{trans.length.toLocaleString()} characters</small></div><p className="review-tip">{browserNeural&&readWith&&!changedSettings?'Listen and edit below. Recheck words keeps your draft.':'Listen to the recording and correct the words below.'} For one Hindi voice, write English words in Devanagari too. Mixed scripts can switch voices.</p>{changedSettings&&<p role="status" className="alert-box">Your settings changed. Transcribe again to compare without replacing your draft, or generate from the text below.</p>}
 {reviewAudio&&trans.trim()&&<audio className="w-full mt-2" controls preload="metadata" aria-label="Replay recording while reviewing" src={reviewAudio} onPlay={e=>document.querySelectorAll('audio').forEach(a=>{if(a!==e.currentTarget)a.pause()})}/>}
 <textarea spellCheck={false} lang={language} aria-label="Editable transcript"  rows={3} disabled={!!busy} value={trans} onChange={e=>editTranscript(e.target.value)} placeholder={language==='hi'?'Enter Hindi text in Devanagari':'Enter English text'} className="w-full border rounded p-3 mt-3"/>
 {needsCorrection&&<p className="alert-box" role="status">Listen and replace […] with the missing words before generating.</p>}
 {expanded!==trans&&<details className="review-details"><summary>Preview initials in Hindi</summary>
 <p lang="hi" className="break-words">{expanded}</p>
 <button className="btn" disabled={!!busy} onClick={()=>{setPrevious(trans);editTranscript(expanded)}}>Use Hindi letter names</button></details>}
 {mixed&&<p role="status" className="alert-box">Hindi and English use different voices. Write English names in Devanagari for a consistent Hindi voice.</p>}
 {trans.trim()&&<div className="row wrap mt-2"><small>{trans.trim().split(/\s+/u).length} words · Numbers are read digit by digit</small><a className="link" download="SwarAI-transcript.txt" href={transcriptDownload(trans)}>Save transcript</a></div>}
 {alternative&&!changedSettings&&<div className="alternative"><small>Other reading{otherSource&&' · '+otherSource}</small><p>{alternative}</p>
 {differences.length>0&&<div className="word-check">
 <strong>Check these words</strong><small>Listen first. Tap a change to apply just that part.</small>
 <p lang={language}>{differences.map((d,i)=><span key={i}>{trans.slice(i?differences[i-1].end:0,d.start)}<mark>{d.from||'＋'}</mark></span>)}{trans.slice(differences.at(-1)!.end)}</p>
 <div className="row wrap">{differences.map((d,i)=><button type="button" key={i} className="btn" disabled={!!busy} onClick={()=>{setPrevious(trans);editTranscript(acceptDifference(trans,d))}}>
 {d.from&&d.to?d.from+' → '+d.to:d.from?'Remove “'+d.from+'”':'Add “'+d.to+'”'}</button>)}</div>
 </div>}<button className="link" disabled={!!busy} onClick={()=>{setPrevious(trans);setAlternative(trans);setOtherSource('Previous draft');editTranscript(alternative)}}>Swap readings</button></div>}
 {previous&&previous!==trans&&<button className="link" disabled={!!busy} onClick={()=>{editTranscript(previous);setPrevious(trans)}}>Restore previous text</button>}
 <div className="row wrap"><button className="btn" disabled={!!busy||preparing||!a} onClick={()=>convert(a,undefined,true)}>{trans?(changedSettings?'Apply settings and review':browserNeural&&readWith?'Recheck words':'Transcribe again'):'Transcribe only'}</button>
 {browserNeural&&language==='hi'&&a&&readWith&&!changedSettings&&trans.trim()&&<button type="button" className="btn" disabled={!!busy||preparing} onClick={()=>convert(a,undefined,true,true)} title="Downloads the other model on first use. Your draft is kept.">Check with {small?'Compact · 78 MiB':'Hindi Small · 181 MiB'}</button>}
 <button className="btn primary" disabled={needsCorrection||!!busy||preparing||!trans.trim()} onClick={()=>convert(a,trans)}>Generate from transcript</button></div><details className="review-details"><summary>How AI voice regeneration works</summary><p>Whisper ASR + MMS neural TTS. A new voice is synthesized; original speaker identity is not preserved. For a consistent Hindi TTS voice, keep the transcript in Devanagari, including Hindi spellings of English words. Academic/non-commercial research only. Audio stays on your device. {portable?'Review all words, especially mixed-language phrases.':'Local recognition is Hindi-focused; reviewed Hindi and English text uses respective voices.'} Adaptive recognition analyzes the whole clip first and retries uncertain results; the fast mode uses a single pass. Always review uncertain words. Compare mode checks a second full reading with different preprocessing. Agreement cannot verify every word. The complete transcript stays editable and synthesis has a separate 4,000-character interactive budget.</p></details></section>}
 </div>
 {hostedModes&&<div className="install-note"><div className="install-icon"><ArrowUpRight/></div><div><b>Keep SwarAI on your phone</b><small>Choose Install app or Add to Home Screen from your browser menu. Instant mode works offline after the app assets are cached; AI needs first-use model data.</small></div><span className="pill good">Optional install</span></div>}
 {(browserNeural||!portable)&&<section className="workspace-card optional-workspace"><details open={!portable}><summary><div><div className="eyebrow">OPTIONAL RESEARCH LAB</div><h2><Activity/>{portable?'Laptop GPU methods':'GPU method library'}</h2><small>{portable?'Not required for the two browser modes above.':'Local CUDA research experiments'}</small></div><span className="summary-chevron" aria-hidden>⌄</span></summary><div className="row wrap"><div><div className="eyebrow">TRAINED RESEARCH MODELS</div><h2><Activity/>{browserNeural?'GPU method library':'Local GPU workspace'}</h2></div><span className={'pill '+(!portable&&groups.residual.length===3?'good':'')}>{portable?'Optional laptop lab':groups.residual.length+'/3 ready'}</span></div><p>{browserNeural?'The optional trained research pilots run in a private laptop workspace; no browser audio is transferred.':'Device: '+(status?.device||'Connecting')}. Synthetic-pair benchmark only; authentic whisper accuracy is not yet validated.</p>{devicePhone&&<p className="alert-box">Phone users can use both on-device modes above without a laptop. Only these optional GPU experiments require a running laptop backend. <a className="link" href="https://github.com/shivamkr03-s/Convert-Whisper-to-Voice/blob/main/docs/MobileGPUCompanion.md" target="_blank" rel="noopener noreferrer">Private phone GPU companion setup</a></p>}{localMissing&&<p role="status">Requested method is not installed. Run Setup-Research-Pilot.bat, then refresh.</p>}<div className="gpu-grid">{pilotBenchmark.map(item=>{const k=item.key,ready=!!status?.models[k],value=portable?item.wer:gpuMetrics[k]?.WER;return <article key={k} className={'gpu-card '+(chosenGPU===k?'selected':'')}><Activity className="gpu-icon"/><small className="tag">{portable?'Trained pilot':ready?'Ready · synthetic pilot':'Setup required'}</small><h3>{item.name}</h3><div className="gpu-stats"><div><small>Synthetic WER ↓</small><b>{value!=null?(100*value).toFixed(2)+'%':'—'}</b></div><small>Epoch {item.epoch}</small></div>{portable?(devicePhone?<a className="btn" href="https://github.com/shivamkr03-s/Convert-Whisper-to-Voice/blob/main/docs/MobileGPUCompanion.md" target="_blank" rel="noopener noreferrer">Optional setup guide <ArrowUpRight/></a>:<a className="btn" href={localMethodUrl(k)} target="_blank" rel="noopener noreferrer">Open local GPU workspace <ArrowUpRight/></a>):<button className="btn" disabled={!!busy||!ready} onClick={()=>select(k)}>{chosenGPU===k?'Selected':'Use method'}</button>}</article>})}</div><div className="row wrap mt-3">{portable?<a className="link" href="https://github.com/shivamkr03-s/Convert-Whisper-to-Voice/tree/main/research_checkpoints" target="_blank" rel="noopener noreferrer">Model downloads and installation instructions <ArrowUpRight/></a>:<><button className="btn" onClick={()=>void refreshStatus()}>Refresh model status</button><small>Real-pair models: {groups.real.length}/3 verified</small></>}</div></details></section>}


 {a&&!portable&&<div className="row wrap"><button className="link" onClick={()=>go(1)}>{t('Analyze audio','विश्लेषण करें')}<ArrowUpRight/></button>
 {status?.models.asr&&!trans&&!showReview&&<button className="link" onClick={()=>api('audio/transcribe',{audio:a.audio}).then(j=>text(j.text)).catch(e=>err(String(e)))}>{t('Transcribe Hindi','हिंदी में लिखें')}</button>}</div>}

 {trans&&!showReview&&<section><h2>{t('Hindi transcript','हिंदी प्रतिलेख')}</h2><p>{trans}</p></section>}
 {portable?<p>{t('Audio stays in this tab. Download the WAV before closing it.','ऑडियो इसी टैब में रहता है। बंद करने से पहले WAV डाउनलोड करें।')}</p>:<details><summary>{t('How it works','यह कैसे काम करता है')}</summary><p>{t('Start with a short phrase. Choose a method, convert and listen to both clips. Use Audio analysis to inspect the result or Dataset studio to record paired examples for training.','एक छोटा वाक्य रिकॉर्ड करें। तरीका चुनें और दोनों आवाज़ें सुनें। विश्लेषण में परिणाम देखें या डेटासेट में जोड़ी बनाएँ।')}</p></details>}</>
 return <div className="shell"><aside><div className="brand"><span><AudioLines size={26}/></span>Swar<b>AI</b></div>
 <nav aria-label="Studio navigation">{nav.map(([en,h,I],i)=>portable&&!(browserNeural?[0,2,5]:[0,5]).includes(i)?null:<button key={en} className={page===i?'active':''} onClick={()=>go(i)}><I/>{t(en,h)}</button>)}</nav>
 <div className="privacy"><ShieldCheck/><strong>{t('Private by default','निजी रिकॉर्डिंग')}</strong><p>{t('Recordings stay on this device unless you export them.','रिकॉर्डिंग इस डिवाइस पर रहती हैं।')}</p></div></aside>
 <main><header><div className="flex items-center gap-2"><span className={status?'dot':''}/>{portable?t('Browser studio','ब्राउज़र स्टूडियो'):status?t('Local workspace','स्थानीय कार्यक्षेत्र'):t('Connecting…','कनेक्ट कर रहे हैं…')}</div>
 <div className="flex items-center gap-5"><button aria-label="Change display language" onClick={()=>hindi(!hi)}><Languages/>{t('हिन्दी','English')}</button><button aria-label="Theme" onClick={()=>theme(!light)}>{light?<Moon/>:<Sun/>}</button></div></header>
 <motion.div className="content" key={page} initial={{opacity:0,y:4}} animate={{opacity:1,y:0}}>
 {page===0?studio:page===1?<Analysis t={t} a={a} b={b}/>:page===2?(browserNeural?<BrowserDataset t={t}/>:<Recorder t={t}/>):page===3?<Models t={t} status={status}/>:page===4?<Archive t={t} open={(x,y,r)=>{reset(x);output(y);text(r.transcript);seconds(r.seconds);choose(r.method);go(0)}}/>:<About t={t}/>}
 <footer>SwarAI &nbsp; / &nbsp; From Whispers to Words</footer>
 </motion.div></main></div>
}
createRoot(document.getElementById('root')!).render(<App/>)
