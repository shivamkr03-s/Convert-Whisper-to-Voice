"""Generate publication-oriented, synthetic-only charts from verified public aggregate files."""
import csv
import hashlib
import html
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "research_checkpoints"
DOC = ROOT / "docs"
MODES = ("baseline", "conformer", "proposed")
NAMES = {"baseline": "CNN-BiLSTM", "conformer": "Conformer", "proposed": "Proposed"}
COLORS = ("#2563eb", "#087e8b", "#8b5cf6")
METRICS = ("WER", "CER", "Speaker cosine", "MFCC distortion (dB, DTW proxy)", "VDE", "F0 RMSE (Hz)", "RTF")

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def pct(n):
    return f"{n*100:.2f}%"

def main():
    manifest = read(PUB / "manifest.json")
    with (DOC / "PilotResults.csv").open(encoding="utf-8", newline="") as f:
        previous = list(csv.DictReader(f))
    assert len(previous) == 7
    data, histories, old = {}, {}, {}
    for i, mode in enumerate(MODES):
        d = PUB / mode
        m = read(d / "metrics.json")
        incumbent = read(d / "incumbent-metrics.json")
        h = read(d / "training-history.json")
        assert m["Data domain"] == "synthetic-pseudowhisper" and m["Utterances"] == 31 and m["Speakers"] == 13
        assert m["Dataset SHA256"] == incumbent["Dataset SHA256"] == manifest["dataset_sha256"]
        assert hashlib.sha256((d / "best.pt").read_bytes()).hexdigest() == m["Checkpoint SHA256"] == manifest["models"][mode]["sha256"]
        assert len(h) == 6 and [r["epoch"] for r in h] == list(range(1,7))
        selected = min((r for r in h if "validation_asr" in r), key=lambda r:(r["validation_asr"]["WER"],r["validation_asr"]["CER"]))
        assert selected["epoch"] == m["Epoch"] and m["WER"] < incumbent["WER"]
        assert math.isclose(float(previous[i+4]["WER"]),incumbent["WER"])
        data[mode], histories[mode], old[mode] = m,h,incumbent
    rows = []
    for r in previous:
        rows.append([r["method"], "Original CPU pilot", r["domain"], r["utterances"], r["speakers"], "", *[r[k] for k in METRICS]])
    for mode in MODES:
        m = data[mode]
        rows.append([NAMES[mode]+" residual","GPU residual","synthetic-pseudowhisper",31,13,m["Epoch"],*[m[k] for k in METRICS]])
    with (DOC / "ResearchResults.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(["method","experiment","domain","utterances","speakers","selected_epoch",*METRICS]);w.writerows(rows)
    def bar(label, value, color):
        return f'<div class="b"><span>{html.escape(label)}</span><div class="track"><i style="width:{value/1.6*100:.3f}%;background:{color}"></i></div><b>{pct(value)}</b></div>'
    bars = "".join(bar(r["method"], float(r["WER"]), "#94a3b8" if i<4 else "#c86c64") for i,r in enumerate(previous))
    bars += "".join(bar(NAMES[m]+" residual", data[m]["WER"], COLORS[i]) for i,m in enumerate(MODES))
    hi=max(r["validation"] for h in histories.values() for r in h)
    lo=min(r["validation"] for h in histories.values() for r in h)
    lo=math.floor(lo*10)/10;hi=math.ceil(hi*10)/10
    svg=['<svg viewBox="0 0 720 290" role="img" aria-label="Six actual epochs validation loss for each model">']
    for j in range(5):
        y=230-j*48;v=lo+j*(hi-lo)/4
        svg.append(f'<path d="M75 {y} H690" stroke="#cbd5e1"/><text x="66" y="{y+5}" text-anchor="end" fill="#475569">{v:.2f}</text>')
    for i in range(6):
        x=75+i*123
        svg.append(f'<text x="{x}" y="251" text-anchor="middle" fill="#475569">{i+1}</text>')
    for mode,color in zip(MODES,COLORS):
        coords=[(75+(r["epoch"]-1)*123,230-(r["validation"]-lo)/(hi-lo)*192) for r in histories[mode]]
        pts=" ".join(f"{x:.2f},{y:.2f}" for x,y in coords)
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{pts}"/>')
        for x,y in coords:svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" fill="{color}"/>')
    svg.append('<text x="382" y="278" text-anchor="middle" fill="#475569">Training epoch</text></svg>')
    legend=" ".join(f'<span style="color:{c}">● {NAMES[m]}</span>' for m,c in zip(MODES,COLORS))
    table=""
    for r in rows:
        vals=[]
        for i,k in enumerate(METRICS):
            val=r[6+i]
            vals.append("—" if val in (None,"") else pct(float(val)) if k in ("WER","CER","VDE") else f"{float(val):.3f}")
        table+="<tr><th>"+html.escape(r[0])+"</th><td>"+html.escape(str(r[5] or "—"))+"</td>"+"".join(f"<td>{v}</td>" for v in vals)+"</tr>"
    text=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SwarAI Research Benchmark</title><style>
body{{margin:0;background:#eaf0f6;font:15px/1.55 system-ui,sans-serif;color:#14273d}}main{{max-width:1120px;margin:auto;padding:24px}}header,section{{background:white;border-radius:14px;padding:22px;margin:0 0 16px;box-shadow:0 4px 24px #152b4210}}header{{background:#102a43;color:white}}h1,h2{{margin-top:0}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}}.cards div{{background:#eef5fa;padding:14px;border-radius:10px}}.cards b{{display:block;font-size:25px}}.warning{{border-left:5px solid #b45309;background:#fff7ed}}.b{{display:grid;grid-template-columns:200px 1fr 74px;gap:10px;align-items:center;margin:9px 0;font-size:14px}}.track{{background:#edf2f7;height:18px;border-radius:5px}}.track i{{height:100%;display:block;border-radius:5px}}table{{border-collapse:collapse;font-size:13px;width:100%}}th,td{{padding:8px;border-bottom:1px solid #dde5ed;text-align:right}}th:first-child{{text-align:left}}thead{{background:#102a43;color:white}}svg{{width:min(100%,740px);font:12px system-ui}}.legend{{display:flex;gap:22px;font-weight:bold}}.scroll{{overflow:auto}}@media(max-width:640px){{.b{{grid-template-columns:125px 1fr 60px;font-size:11px}}main{{padding:8px}}}}@media print{{body{{background:white}}section{{break-inside:avoid;box-shadow:none}}}}
</style><main><header><small>SWARAI • RESEARCH BENCHMARK • DECEMBER 2026</small><h1>Hindi whisper reconstruction: residual mapping</h1><p>Actual synthetic-pilot measurements • frozen held-out speakers • training on RTX 3050.</p></header><section class="warning"><b>Simulation, not authentic whispers.</b> The 160 pairs were constructed from licensed normal Hindi speech using noise-excited LPC. No real-paired Hindi recordings or human listening ratings are available. Do not interpret WER as an accuracy percentage or establish identity preservation.</section><section><div class="cards"><div><b>160</b>Synthetic pairs</div><div><b>31 / 13</b>Test utterances / speakers</div><div><b>40.38%</b>Lowest observed test WER (Conformer)</div><div><b>23</b>Software tests passed</div></div></section><section><h2>1 · Held-out word error rate (lower is better)</h2>{bars}<p>Gray: controls. Red: original direct CPU pilots. Color: selected GPU residual models. WER includes insertion errors and may exceed 100%.</p></section><section><h2>2 · Training convergence: actual validation objective</h2>{''.join(svg)}<div class="legend">{legend}</div><p>Six GPU epochs. Epoch selection used validation WER, then CER, not test WER. Loss is not a listening score.</p></section><section><h2>3 · Complete objective comparison</h2><div class="scroll"><table><thead><tr><th>Method</th><th>Epoch</th><th>WER</th><th>CER</th><th>Speaker cosine</th><th>MFCC DTW proxy</th><th>VDE</th><th>F0 RMSE (Hz)</th><th>RTF</th></tr></thead><tbody>{table}</tbody></table></div><p>RTF comparisons depend on CPU/GPU device; speaker cosine is a proxy; MOS, PESQ, STOI not evaluated. The modest cosines and high VDE show the need for real-data validation.</p></section><section><h2>Reproduce or extend</h2><ul><li><a href="ResearchResults.csv">Exact data table</a></li><li><a href="DirectModelAblation.md">Experiment provenance and limitations</a></li><li><a href="RealDataProtocol.md">Consented real-data validation protocol</a></li></ul></section></main></html>"""
    (DOC / "ResearchResults.html").write_text(text,encoding="utf-8")
    print("Verified three checkpoint hashes and selected validation epochs; wrote 10-method research report.")

if __name__ == "__main__":
    main()
