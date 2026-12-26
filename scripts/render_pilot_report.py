"""Render a self-contained report from actual completed synthetic result files."""
import csv
import html
import json
from pathlib import Path
from ml.features import ROOT

MODES=('whisper','gain','dsp','regen','baseline','conformer','proposed')
NAMES={'whisper':'Raw pseudo-whisper','gain':'Gain normalization','dsp':'DSP harmonic','regen':'Hindi ASR + TTS','baseline':'CNN + BiLSTM','conformer':'Conformer','proposed':'WavLM + ECAPA + Conformer'}
DIRECT=MODES[4:]
RESULTS=ROOT/'results'


def pct(x):return 'Not evaluated' if x is None else f'{100*x:.2f}%'
def num(x,digits=3):return 'Not evaluated' if x is None else f'{x:.{digits}f}'
def esc(x):return html.escape(str(x))


def main():
    scores={m:json.loads((RESULTS/(m+'-synthetic')/'metrics.json').read_text()) for m in MODES}
    for m,v in scores.items():
        if v.get('Data domain')!='synthetic-pseudowhisper' or v.get('Utterances')!=31 or v.get('Speakers')!=13:raise ValueError(f'Unverified result {m}')
        import hashlib
        if m in DIRECT:
            path=RESULTS/(m+'-synthetic')/'best.pt'
            if hashlib.sha256(path.read_bytes()).hexdigest()!=v.get('Checkpoint SHA256'):raise ValueError(f'Checkpoint mismatch {m}')
    histories={m:json.loads((RESULTS/(m+'-synthetic')/'training-history.json').read_text()) for m in DIRECT}
    for m,rows in histories.items():
        if len(rows)!=10:raise ValueError(f'Expected 10 actual epochs for {m}')
    keys=('WER','CER','Speaker cosine','MFCC distortion (dB, DTW proxy)','VDE','F0 RMSE (Hz)','RTF')
    out=ROOT/'docs';out.mkdir(exist_ok=True)
    with (out/'PilotResults.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['method','domain','utterances','speakers',*keys]);writer.writerows([[NAMES[m],scores[m]['Data domain'],scores[m]['Utterances'],scores[m]['Speakers'],*[scores[m].get(k) for k in keys]] for m in MODES])
    rows=''.join(f"<tr><th>{esc(NAMES[m])}</th><td>{pct(scores[m]['WER'])}</td><td>{pct(scores[m]['CER'])}</td><td>{num(scores[m]['Speaker cosine'])}</td><td>{num(scores[m][keys[3]],2)}</td><td>{pct(scores[m]['VDE'])}</td><td>{num(scores[m]['F0 RMSE (Hz)'],1)}</td><td>{num(scores[m]['RTF'])}</td></tr>" for m in MODES)
    maxwer=max(v['WER'] for v in scores.values())
    bars=''.join(f"<div class='bar-row'><span>{esc(NAMES[m])}</span><div class='track'><b style='width:{100*scores[m]['WER']/maxwer:.2f}%;background:{'#c35950' if m in DIRECT else '#3e82a1'}'></b></div><strong>{pct(scores[m]['WER'])}</strong></div>" for m in MODES)
    colors=('#3d79ab','#a476cc','#cf9468');coords=[];legends=[]
    high=max(r['validation'] for h in histories.values() for r in h);low=min(r['validation'] for h in histories.values() for r in h)
    for m,c in zip(DIRECT,colors):
        pts=' '.join(f'{50+(r["epoch"]-1)*52:.2f},{185-(r["validation"]-low)/(high-low)*155:.2f}' for r in histories[m])
        coords.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="3"/>');legends.append(f'<span style="color:{c}">{esc(NAMES[m])}: {histories[m][0]["validation"]:.3f} → {histories[m][-1]["validation"]:.3f}</span>')
    ticks=''.join(f'<text x="{50+(ep-1)*52}" y="207" text-anchor="middle" fill="#506177">{ep}</text>' for ep in range(1,11))
    best=min(MODES,key=lambda m:scores[m]['WER']);direct_best=min(DIRECT,key=lambda m:scores[m]['WER']);worse=all(scores[m]['WER']>scores['whisper']['WER'] for m in DIRECT)
    flag='Every learned direct pilot had higher WER than the raw pseudo-whisper control.' if worse else 'The direct models require real-domain validation; this comparison is only on simulated input.'
    result=f"""<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>SwarAI | Synthetic pilot results</title><style>body{{background:#eef2f7;color:#162a42;font:15px/1.55 Arial,sans-serif;margin:0}}main{{max-width:1080px;margin:auto;padding:32px 18px}}.hero{{background:#102a43;color:#fff;border-radius:18px;padding:25px}}h1{{margin:0;font-size:30px}}h2{{font-size:20px;margin-top:0}}.eyebrow{{letter-spacing:.15em;text-transform:uppercase;font-size:11px;color:#91cff2}}.card{{background:white;border:1px solid #d7e0e8;border-radius:14px;margin:14px 0;padding:18px}}.warning{{border-left:5px solid #bf514a;background:#fff5f2}}.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px}}.stat{{padding:14px;background:#f0f6fa;border-radius:9px}}.stat strong{{font-size:24px;display:block}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:9px;border-bottom:1px solid #dce5ec;text-align:right}}th:first-child{{text-align:left}}thead{{background:#102a43;color:white}}.bar-row{{display:grid;grid-template-columns:180px 1fr 68px;gap:10px;align-items:center;margin:9px 0;font-size:13px}}.track{{background:#e5edf2;border-radius:6px;height:16px}}.track b{{display:block;height:100%;border-radius:6px}}svg{{width:100%;max-width:600px}}.legend{{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;font-weight:bold}}.muted{{color:#536b80;font-size:12px}}@media print{{body{{background:white}}.card{{break-inside:avoid}}main{{padding:0}}}}</style></head><body><main><header class='hero'><div class='eyebrow'>SwarAI · Research experiment · CPU · Dec 2026</div><h1>Hindi whisper-to-normal speech: synthetic pilot</h1><p>Three trained direct neural architectures, four controls, one frozen unseen-speaker test set.</p></header><section class='card warning'><h2>Result: not ready for real-world conversion</h2><b>{flag}</b><p>Best overall ASR WER: {esc(NAMES[best])} ({pct(scores[best]['WER'])}); best direct architecture: {esc(NAMES[direct_best])} ({pct(scores[direct_best]['WER'])}). These are error rates, not accuracy. A completed training run or valid WAV output does not prove intelligibility or identity.</p></section><section class='card'><h2>Dataset and protocol</h2><div class='stats'><div class='stat'><strong>160</strong>licensed synthetic pairs</div><div class='stat'><strong>69</strong>source speakers</div><div class='stat'><strong>97 / 32 / 31</strong>train / validation / test</div><div class='stat'><strong>13</strong>held-out speakers</div></div><p>Normal Hindi clips from IndicVoices-R (CC BY 4.0), noise-excited LPC pseudo-whisper generation. Train/validation/test speakers are disjoint. 13.7 minutes of normal speech. Real human whisper recordings: zero.</p></section><section class='card'><h2>Word error rate · lower is better</h2>{bars}<p class='muted'>WER can exceed 100% due to insertions; this is measured transcription error, not a percentage of accuracy.</p></section><section class='card'><h2>Held-out benchmark (31 utterances, 13 speakers)</h2><div class='scroll'><table><thead><tr><th>Method</th><th>WER ↓</th><th>CER ↓</th><th>Speaker cosine ↑</th><th>MFCC proxy ↓</th><th>VDE ↓</th><th>F0 RMSE Hz ↓</th><th>RTF ↓</th></tr></thead><tbody>{rows}</tbody></table></div><p class='muted'>Speaker cosine is a proxy, not identity accuracy. MFCC distortion is DTW-based, not standard MCD. F0 RMSE only for jointly voiced frames. MOS, PESQ, STOI not evaluated. RTF excludes feature measurement and ASR scoring.</p></section><section class='card'><h2>Validation loss across ten actual epochs</h2><svg viewBox='0 0 560 220' role='img' aria-label='Actual validation loss by epoch'><path d='M50 185 H530 M50 30 V185' stroke='#b4c3d1'/><text x='10' y='34' fill='#506177'>{high:.2f}</text><text x='10' y='185' fill='#506177'>{low:.2f}</text>{''.join(coords)}{ticks}</svg><div class='legend'>{''.join(legends)}</div><p class='muted'>The training objective decreased but is not a naturalness metric.</p></section><section class='card'><h2>What next</h2><ol><li>Collect a substantially larger consented normal/real-whisper Hindi corpus, preserving speaker-disjoint test sets.</li><li>Use a language-appropriate neural vocoder and tune models on validation only.</li><li>Evaluate transcription, speaker identity, blinded human listening and latency on unseen real whispers.</li></ol><p>Read <a href='SyntheticPilot.md'>the reproducibility notes</a> and <a href='PilotResults.csv'>the actual numeric table</a>. The local models are clearly marked synthetic pilots; the Vercel site is the browser ASR/TTS baseline.</p></section></main></body></html>"""
    (out/'PilotResults.html').write_text(result,encoding='utf-8')
    print('Wrote validated pilot report',out/'PilotResults.html')
if __name__=='__main__':main()
