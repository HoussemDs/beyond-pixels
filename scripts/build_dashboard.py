"""Interactive dashboard of the paper runs (Plotly): training traces, per-subject margins, causal-reliance shift, seed strip,
dose-response. Reads manifest.csv, curves.json, predictions CSVs and bootstrap_summary.json.
  .venv/bin/python scripts/build_dashboard.py  ->  outputs/analysis/dashboard.html"""
import csv, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
COL = {"CNN base v2": "#0072B2", "CNN arm all": "#E69F00", "CNN v1 (published)": "#999999", "Diffusion": "#009E73",
       "CNN arm aug": "#CC79A7", "CNN arm stab": "#D55E00", "CNN arm dropout": "#56B4E9"}
def group(r):
    if r["family"] == "diffusion":
        return "Diffusion"
    p = r["protocol"]
    return {"v1": "CNN v1 (published)", "v2": "CNN base v2"}.get(p, "CNN arm " + p.replace("v2-", ""))
rows = [r for r in csv.DictReader(open(ROOT / "outputs/manifest.csv")) if r["usable"] == "yes"]
# keep one diffusion rule (final step) so a run is not drawn twice
rows = [r for r in rows if r["family"] == "cnn" or "final" in r["selection"]]

def read(r):
    p = ROOT / r["pred_csv"]
    if not r["pred_csv"] or not p.exists():
        return None
    d = pd.read_csv(p)
    if "filename" not in d.columns or "bias_label" not in d.columns:  # legacy 11 Nov files
        return None
    if "image_set" in d.columns:
        d["image_set"] = d["image_set"].replace({"paired_nobias": "paired"})
    for c, v in (("split", "test"), ("image_set", "own"), ("noise_seed", 0)):
        if c not in d.columns:
            d[c] = v
    if r["family"] == "cnn":
        if "epoch_rule" in d.columns:
            d = d[d["epoch_rule"] == "best_matched_val"]
        a = d[["logit_c0", "logit_c1"]].to_numpy()
    else:
        d = d[d["noise_seed"] == 0]
        a = -d[["score_c0", "score_c1"]].to_numpy()  # error: lower is better, so negate to get a score
    y = d["class_label"].to_numpy().astype(int)
    d = d.assign(m=a[np.arange(len(y)), y] - a[np.arange(len(y)), 1 - y])
    return d[d["split"] == "test"]

traces, margins, shifts, strip = [], [], [], []
for r in rows:
    g = group(r); biased = r["scenario"] == "near_bias" and r["subset"] == "r0.95"
    ctrl = r["scenario"] == "no_bias" and r["subset"] == "n740"
    if r["family"] == "cnn" and (biased or ctrl):
        cj = ROOT / Path(r["summary_path"]).parent / "curves.json"
        if cj.exists():
            h = json.load(open(cj))
            traces.append(dict(g=g, ctrl=ctrl, seed=r["train_seed"], hist=h["history"], sel=h.get("best_matched_val_epoch")))
    if biased or ctrl:
        strip.append(dict(g=g, ctrl=ctrl, seed=r["train_seed"], draw=r["draw"], gap=100 * float(r["gap"]) if r["gap"] != "" else None))
    if biased:
        d = read(r)
        if d is None:
            continue
        own = d[d["image_set"] == "own"].set_index("filename"); sd = own["m"].std()
        for lab, sub in (("aligned", own[own["class_label"] == own["bias_label"]]), ("conflicting", own[own["class_label"] != own["bias_label"]])):
            margins.append(dict(g=g, grp=lab, v=(sub["m"] / sd).round(3).tolist(), seed=r["train_seed"]))
        pr = d[d["image_set"] == "paired"].set_index("filename")
        if len(pr):
            j = own.join(pr["m"].rename("mp"), how="inner"); j = j[j["bias_label"] == 1]
            for lab, sub in (("aligned", j[j["class_label"] == j["bias_label"]]), ("conflicting", j[j["class_label"] != j["bias_label"]])):
                shifts.append(dict(g=g, grp=lab, v=((sub["m"] - sub["mp"]) / sd).round(3).tolist(), seed=r["train_seed"]))
diff_curves = []
for f in sorted((ROOT / "outputs/kaggle").glob("*/chain-r095-d12/outputs/curve_*.csv")):
    c = pd.read_csv(f); diff_curves.append(dict(name=f.stem.replace("curve_", ""), step=c["step"].tolist(), gap=(100 * c["gap"]).tolist(),
                                              conf=(100 * c["acc_conflicting"]).tolist(), vm=(100 * c["val_matched_acc"]).tolist(), dl=c["val_denoise_loss_true_label"].tolist()))
data = json.dumps(dict(col=COL, traces=traces, margins=margins, shifts=shifts, strip=strip, diff=diff_curves))
html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Shortcut Twins runs</title>
<script src="plotlylib.js"></script>
<style>:root{--bg:#fff;--fg:#1a1a1a;--mut:#666}@media(prefers-color-scheme:dark){:root{--bg:#16181c;--fg:#e8e8e8;--mut:#9aa}}
body{background:var(--bg);color:var(--fg);font:14px system-ui;margin:16px;max-width:1100px}h1{font-size:20px}h2{font-size:16px;margin:30px 0 2px}p{color:var(--mut);margin:2px 0 6px}.c{height:380px}.c2{height:300px}</style>
<h1>Shortcut Twins: how the runs behave (preliminary)</h1><p>near_bias r0.95 (strong shortcut). Solid = biased cell, dashed = matched no_bias control. Colour = model.</p>
<h2>1. CNN training traces</h2><p>Per epoch, every seed. Marker = epoch picked by the matched-validation rule (never by test). Trace = how training evolves, not a result.</p>
<div id=t1 class=c2></div><div id=t2 class=c2></div><div id=t3 class=c2></div>
<h2>2. Diffusion training checkpoints (draws 1 and 2 and their controls)</h2><p>Gap and conflicting accuracy of the EMA checkpoints saved during training, and the held-out denoising loss.</p><div id=d1 class=c2></div><div id=d2 class=c2></div>
<h2>3. Per-subject margin on the test set</h2><p>Margin = score of the true class minus the other class, divided by the run's own spread (higher = more confident and right). Conflicting subjects are where a shortcut model fails.</p><div id=m class=c></div>
<h2>4. Causal reliance: how much each subject's margin drops when the bias is removed</h2><p>Same subject, own image minus paired no_bias image (only subjects that carry the bias). Right of 0 = the model leaned on the bias.</p><p>Left: subjects whose bias agrees with their label. Right: subjects whose bias disagrees (removing it should help, so the drop is negative).</p><div id=s class=c2></div><div id=s2 class=c2></div>
<h2>5. Every seed and draw</h2><p>One dot per run, no averaging. Spread shows seed and draw variance; dashed zone around 0 = controls.</p><div id=g class=c></div>
<script>
const D=__DATA__, col=D.col;
const dark=matchMedia('(prefers-color-scheme: dark)').matches, fg=dark?'#e8e8e8':'#1a1a1a', gr=dark?'#2c2f36':'#e3e3e3';
const L=(t,x,y)=>({title:{text:t,font:{size:13}},paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font:{color:fg,size:11},margin:{l:55,r:10,t:30,b:40},xaxis:{title:x,gridcolor:gr,zerolinecolor:gr},yaxis:{title:y,gridcolor:gr,zerolinecolor:gr},legend:{orientation:'h',y:-0.25}});
const seen={};const lg=(g,c)=>{const k=g+c;const s=!seen[k];seen[k]=1;return s};
function curve(div,key,title,y){const tr=[];D.traces.forEach(t=>{const x=t.hist.map(h=>h.epoch),v=t.hist.map(h=>h[key]);
 tr.push({x,y:v,mode:'lines',name:t.g+(t.ctrl?' control':''),legendgroup:t.g+t.ctrl,showlegend:lg(t.g,t.ctrl)&&true,line:{color:col[t.g],dash:t.ctrl?'dash':'solid',width:1.6},opacity:.8,text:'seed '+t.seed,hovertemplate:'%{text} epoch %{x}: %{y:.3f}'});
 if(t.sel!=null&&v[t.sel]!=null)tr.push({x:[t.sel],y:[v[t.sel]],mode:'markers',marker:{color:col[t.g],size:8,symbol:'diamond',line:{color:fg,width:1}},showlegend:false,hoverinfo:'skip'});});
 Plotly.newPlot(div,tr,L(title,'epoch',y),{responsive:true,displayModeBar:false});}
curve('t1','train_loss','Training loss','loss');curve('t2','val_loss','Validation loss (natural val)','loss');curve('t3','val_matched_acc','Matched-validation accuracy (selection criterion)','accuracy');
const dc=['#009E73','#56B4E9','#D55E00','#CC79A7'];
Plotly.newPlot('d1',D.diff.flatMap((c,i)=>[{x:c.step,y:c.gap,mode:'lines+markers',name:c.name+' gap',line:{color:dc[i],dash:c.name.startsWith('no_bias')?'dash':'solid'}}]),L('Gap (points) by training step','step','gap'),{responsive:true,displayModeBar:false});
Plotly.newPlot('d2',D.diff.map((c,i)=>({x:c.step,y:c.dl,mode:'lines+markers',name:c.name,line:{color:dc[i],dash:c.name.startsWith('no_bias')?'dash':'solid'}})),L('Held-out denoising loss by step','step','loss'),{responsive:true,displayModeBar:false});
const gs=[...new Set(D.margins.map(m=>m.g))];
Plotly.newPlot('m',['aligned','conflicting'].flatMap(k=>gs.map(g=>({type:'violin',name:g,x:D.margins.filter(m=>m.g==g&&m.grp==k).flatMap(m=>m.v.map(_=>g+' / '+k)),y:D.margins.filter(m=>m.g==g&&m.grp==k).flatMap(m=>m.v),line:{color:col[g]},fillcolor:col[g]+(k=='aligned'?'55':'aa'),meanline:{visible:true},points:false,showlegend:false,spanmode:'hard'}))),{...L('Margin by subject group','','margin (z)'),xaxis:{tickangle:-25,gridcolor:gr},yaxis:{title:'margin (z)',gridcolor:gr,zerolinecolor:fg}},{responsive:true,displayModeBar:false});
const sg=[...new Set(D.shifts.map(m=>m.g))];
['aligned','conflicting'].forEach((k,i)=>Plotly.newPlot(i?'s2':'s',sg.map(g=>({type:'histogram',name:g,x:D.shifts.filter(m=>m.g==g&&m.grp==k).flatMap(m=>m.v),histnorm:'probability',opacity:.55,marker:{color:col[g]},xbins:{size:.25}})),{...L('Margin drop when the bias is removed: '+k+' subjects','margin own minus paired (z)','share of subjects'),barmode:'overlay'},{responsive:true,displayModeBar:false}));
const sgr=[...new Set(D.strip.map(m=>m.g))];
Plotly.newPlot('g',sgr.flatMap(g=>[false,true].map(c=>({type:'scatter',mode:'markers',name:g+(c?' control':''),x:D.strip.filter(s=>s.g==g&&s.ctrl==c).map(s=>g+(c?' (ctrl)':'')),y:D.strip.filter(s=>s.g==g&&s.ctrl==c).map(s=>s.gap),text:D.strip.filter(s=>s.g==g&&s.ctrl==c).map(s=>'seed '+s.seed+' draw '+s.draw),marker:{color:col[g],size:10,symbol:c?'circle-open':'circle',line:{width:2,color:col[g]}},showlegend:false}))).filter(t=>t.x.length),{...L('Gap per run (points)','','aligned minus conflicting'),xaxis:{tickangle:-25,gridcolor:gr}},{responsive:true,displayModeBar:false});
</script>"""
(ROOT / "outputs/analysis/dashboard.html").write_text(html.replace("__DATA__", data))
print(len(traces), "traces", len(margins), "margin sets", len(shifts), "shift sets", len(diff_curves), "diffusion curves")
