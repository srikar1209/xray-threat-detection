"""Make web/: the detector as INT8, its settings, sample bags and the results table."""
import html
import json
import shutil
from pathlib import Path

R = lambda n: json.loads(Path(f"results/{n}.json").read_text())
cfg, web = json.loads(Path("models/inspector_small.json").read_text()), Path("web")        # the small model runs in the browser
int8 = cfg["detector"].replace(".onnx", "_int8.onnx")
size = R("compress_small")["imgsz"]
(web / "examples").mkdir(exist_ok=True)
for f in (web / "examples").glob("*"):
    f.unlink()
for f in web.glob("*.onnx"):
    f.unlink()
shutil.copy(f"models/{int8}", web / int8)
shutil.copy("models/segmenter.onnx", web / "segmenter.onnx")
shutil.copytree("assets/examples", web / "examples", dirs_exist_ok=True)
samples = [{**e, "file": "examples/" + e["file"]} for e in json.loads(Path("assets/examples.json").read_text())]
keep = {k: cfg[k] for k in ("classes", "threats", "calibration", "low", "high")}
(web / "config.json").write_text(json.dumps({"size": size, "model": int8, "segmenter": "segmenter.onnx", **keep, "examples": samples}))

NAME = {"pidray": "PIDray", "sixray": "SIXray", "opixray": "OPIXray", "clcxray": "CLCXray", "dvxray": "DvXray", "hixray": "HiXray"}
b, data, tri, new = R("before_after"), R("data_v3"), R("triage_small"), "v3_small"
rows = "".join(
    f'<tr><th scope="row">{NAME[s]}</th><td><i class="a" style="width:calc((100% - 56px) * {b["v1"][s]:.2f})"></i><span>{b["v1"][s]:.0%}</span></td>'
    f'<td><i style="width:calc((100% - 56px) * {b[new][s]:.2f})"></i><span>{b[new][s]:.0%}</span></td><td>{data["bags"][s]["test"]:,}</td></tr>'
    for s in sorted(NAME, key=lambda s: -b[new][s]))
t, c = tri["bags_with_threat"], tri["clean_bags"]
share = lambda v: f"{v:.1%}"
section = f"""<!--RESULTS-->
<style>
.res{{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:clamp(28px,5vw,72px)}}.res p{{color:var(--soft);margin:10px 0 18px}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{text-align:left;padding:10px 12px 10px 0;border-bottom:1px solid var(--line);font-weight:400;vertical-align:middle}}thead th{{color:var(--soft);font-size:14px}}
.bars td:nth-child(2),.bars td:nth-child(3){{width:32%}}.bars i{{display:inline-block;height:10px;background:var(--metal);vertical-align:middle;margin-right:8px}}.bars i.a{{background:var(--line)}}
@media(max-width:820px){{.res{{grid-template-columns:minmax(0,1fr)}}}}
</style>
<section class="band"><div class="in res"><div><h2>One scanner is not enough</h2>
<p>The first version learned from one scanner. This one learned from {data["total"]["train"]:,} bags from seven datasets. Score: mAP@50 on test bags, on the items that both versions know.</p>
<table class="bars"><thead><tr><th scope="col">Scanner</th><th scope="col">First version</th><th scope="col">This version</th><th scope="col">Test bags</th></tr></thead><tbody>{rows}</tbody></table></div>
<div><h2>What happens to a bag</h2><p>The limits were set on other bags, before this test.</p>
<table><thead><tr><th scope="col">Decision</th><th scope="col">Bags with a threat</th><th scope="col">Clean bags</th></tr></thead><tbody>
<tr><th scope="row">Alarm</th><td>{share(t["alarm"])}</td><td>{share(c["alarm"])}</td></tr><tr><th scope="row">Review</th><td>{share(t["review"])}</td><td>{share(c["review"])}</td></tr><tr><th scope="row">Clear</th><td>{share(t["clear"])}</td><td>{share(c["clear"])}</td></tr></tbody></table>
<p style="margin-top:18px">So {share(t["clear"])} of bags with a threat would pass. This is a research demo, not a security product.</p></div></div></section>
<!--/RESULTS-->"""
page = (web / "index.html").read_text()
start = page.index("<!--RESULTS-->")
end = page.index("<!--/RESULTS-->") + len("<!--/RESULTS-->") if "<!--/RESULTS-->" in page else start + len("<!--RESULTS-->")
(web / "index.html").write_text(page[:start] + section + page[end:])
print("web/ ready:", int8, round((web / int8).stat().st_size / 1e6, 1), "MB", html.escape(str(len(samples))), "examples")
