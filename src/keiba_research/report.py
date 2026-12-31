"""Offline HTML result browser; missing stages remain visible, no simulated result."""
import argparse, csv, html, json
from pathlib import Path

def esc(s): return html.escape(str(s),quote=True)
def show_json(p):
    if not p.is_file(): return '<p class="pending">未生成</p>'
    return "<pre>"+esc(json.dumps(json.loads(p.read_text(encoding="utf-8")),ensure_ascii=False,indent=2))+"</pre>"
def show_csv(p,limit=250):
    if not p.is_file(): return '<p class="pending">未生成</p>'
    with p.open(encoding="utf-8",newline="") as f:
        rd=csv.reader(f); header=next(rd,[])
        rows=[]
        for i,row in enumerate(rd):
            if i>=limit: break
            rows.append(row)
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in header)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div><small>表示上限 '+str(limit)+' 行。全件は元CSVを確認。</small>'
def bars_coverage(p):
    if not p.is_file():return ""
    rows=list(csv.DictReader(p.open(encoding="utf-8")))
    body=[]
    for r in rows:
        n=int(r["available"]);total=n+int(r["missing"]);pct=100*n/max(total,1)
        body.append(f'<div class="barline"><span>{esc(r["feature"])}</span><div class="track"><div class="bar" style="width:{pct:.3f}%"></div></div><b>{n}/{total}</b></div>')
    return '<div class="bars">'+''.join(body)+'</div>'

def bars_eval(p):
    if not p.is_file():return ""
    obj=json.loads(p.read_text());out=[]
    for split,data in obj.items():
        values=data.get("brier",data.get("A",{}).get("brier",{}))
        if not values:continue
        for k,v in values.items():
            out.append(f'<div class="barline"><span>{esc(split)} · {esc(k)}着</span><div class="track"><div class="bar" style="width:{min(100,1000*float(v)):.3f}%"></div></div><b>{float(v):.5f}</b></div>')
    return '<h3>Brier Score（小さいほど良い）</h3><div class="bars">'+''.join(out)+'</div>'

def build(root,out,study=None,feature_audit=None,baseline=None):
    sections=[]
    if feature_audit:
        sections.append("<section><h2>特徴量取得状況</h2>"+show_json(feature_audit/"feature_audit.json")+bars_coverage(feature_audit/"feature_coverage.csv")+show_csv(feature_audit/"feature_coverage.csv")+"</section>")
    if baseline:
        sections.append("<section><h2>競走のみ A 実測</h2>"+show_json(baseline/"training_A.json")+bars_eval(baseline/"evaluation_A.json")+show_json(baseline/"evaluation_A.json")+show_csv(baseline/"predictions_A.csv")+"</section>")
    if study:
        sections.append("<section><h2>映像抽出状態</h2>"+show_csv(study/"vision_audit.csv")+"</section>")
    for title,name,kind in [
        ("実験情報","manifest.json","json"),
        ("競走30特徴量・欠損","feature_missing.csv","csv"),
        ("専門家コメント照合","cohort.csv","csv"),
        ("意味ベクトル：コサイン類似度","cosine_summary.json","json"),
        ("馬別コサイン類似度","cosine_pairs.csv","csv"),
        ("PLS重み","pls_weights.csv","csv"),
        ("LightGBM重要度","feature_importance.csv","csv"),
        ("着順別融合係数","fusion_coefficients.json","json"),
        ("モデル評価","evaluation.json","json"),
        ("馬別予測・実際着順","predictions.csv","csv")]:
        sections.append("<section><h2>"+esc(title)+"</h2>"+(show_json(root/name) if kind=="json" else show_csv(root/name))+"</section>")
    media=root/"vision"
    links=[]
    if media.exists():
        import os
        for f in sorted(media.rglob("*")):
            if f.is_file() and f.suffix.lower() in {".png",".jpg",".jpeg",".webp",".mp4"}:
                rel=esc(os.path.relpath(f,out.parent))
                label=esc(str(f.relative_to(media)))
                tag=f'<video controls preload="none" src="{rel}"></video>' if f.suffix.lower()==".mp4" else f'<img loading="lazy" src="{rel}" alt="{label}">'
                links.append(f'<figure>{tag}<figcaption>{label}</figcaption></figure>')
    sections.insert(1,"<section><h2>骨格・輪郭・局所相対輝度</h2>"+(''.join(links) or '<p class="pending">未生成 / 未配置</p>')+"</section>")
    vlm=(study or root)/"vlm"; analyses=[]
    if vlm.exists():
        for f in sorted(vlm.rglob("analysis.json")):
            analyses.append("<details><summary>"+esc(str(f.relative_to(vlm)))+"</summary>"+show_json(f)+"</details>")
    sections.insert(2,"<section><h2>VLMの観察根拠・最終自然言語</h2>"+(''.join(analyses) or '<p class="pending">未生成 / 未配置</p>')+"</section>")
    status="結果ファイルを表示中（実験の承認状態は manifest を確認）" if (root/"manifest.json").is_file() else "実験結果未生成。仮のスコアは表示しません。"
    css="""body{font-family:system-ui,sans-serif;background:#f4f6f7;color:#172b39;margin:0}main{max-width:1180px;margin:auto;padding:32px}header{background:#193b50;color:white;padding:24px;border-radius:8px}section{background:white;border:1px solid #dce4e7;padding:20px;margin:16px 0;border-radius:8px}h1{margin:0 0 10px}h2{font-size:18px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f5f6;padding:12px}table{border-collapse:collapse;font-size:13px;white-space:nowrap}td,th{padding:7px;border-bottom:1px solid #e2e8ec;text-align:left}th{background:#e7eff3}.scroll{overflow:auto;max-height:480px}.pending{color:#86621c}figure{display:inline-block;width:min(44%,480px);vertical-align:top;margin:8px}img,video{width:100%;border-radius:5px}figcaption,small{color:#53636c}details{padding:8px;border-bottom:1px solid #ddd}.barline{display:grid;grid-template-columns:minmax(170px,1fr) 2fr 72px;align-items:center;gap:10px;padding:4px;font-size:12px}.track{height:12px;background:#e7eff3;border-radius:5px;overflow:hidden}.bar{background:#227e75;height:100%}.bars{padding:10px 0}.barline b{text-align:right;font-variant-numeric:tabular-nums}"""
    document='<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>競馬予測研究 結果</title><style>'+css+'</style><main><header><h1>競馬予測研究</h1><p>'+esc(status)+'</p></header>'+''.join(sections)+'</main></html>'
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(document,encoding="utf-8")
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("local_results"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--study",type=Path)
    p.add_argument("--feature-audit",type=Path)
    p.add_argument("--baseline",type=Path)
    args=p.parse_args()
    if args.out.exists(): p.error("Choose a new report path")
    build(args.results,args.out,args.study,args.feature_audit,args.baseline)
    print(args.out)
if __name__=="__main__": main()
