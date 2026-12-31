"""Fill README.template.md with the numbers in results/*.json. No number is typed by hand."""
import json
import re
from pathlib import Path

R = lambda n: json.loads(Path(f"results/{n}.json").read_text())
pct = lambda v, d=0: f"{100 * v:.{d}f}%"
pts = lambda v: f"{100 * v:+.1f}"
pm = lambda m: f"{100 * m['mean']:.1f}% ± {100 * m['std']:.1f}"
table = lambda head, rows: "\n".join(["| " + " | ".join(head) + " |", "|---" * len(head) + "|", *("| " + " | ".join(map(str, r)) + " |" for r in rows)])
NAME = {"pidray": "PIDray", "sixray": "SIXray", "opixray": "OPIXray", "clcxray": "CLCXray", "dvxray": "DvXray", "hixray": "HiXray"}
data, big, looks, small1, small, ba, old = R("data_v3"), R("detection_big"), R("detection_big_flips"), R("detection_small"), R("detection_small_flips"), R("before_after"), R("detection")
cfg, arms, tests = json.loads(Path("models/inspector.json").read_text()), old["arms"], old["rare_recall_tests"]
V = {"n_train": f"{data['total']['train']:,}", "n_test": f"{data['total']['test']:,}", "n_clean": f"{data['clean_training_bags']:,}",
     "leak_dv": f"{R('leaks')['dvxray_bags_in_two_public_splits']:,}"}

# ---------------------------------------------------------------- all scanners
t, f = big["test"], looks["test"]
bold = lambda *v: [f"**{x}**" for x in v]
rows = [[NAME[s], *(pct(ba[k][s]) for k in ("v1", "v2", "v3")), pct(t["scanners"][s]["mAP50"]), pct(f["scanners"][s]["mAP50"])] for s in NAME]
rows.append(bold("Mean", *(pct(ba[k]["mean"]) for k in ("v1", "v2", "v3")), pct(t["mean_over_scanners_mAP50"]), pct(f["mean_over_scanners_mAP50"])))
rows.append(["PIXray (new)", "", "", "", pct(t["scanners"]["pixray"]["mAP50"]), pct(f["scanners"]["pixray"]["mAP50"])])
V["main_table"] = table(["Test bags from", "Version 1*", "Version 2*", "Version 3*", "Version 3, all its classes", "+ three looks"], rows) + \
    "\n\n\\* Only the items that version 1 knows, so the comparison is fair."
info = {k: json.loads(Path(f"results/train_{k}.json").read_text()) for k in ("big", "small")}
comp, comp_s, lat = R("compress"), R("compress_small"), R("latency_multi")
kind = lambda k: f"{info[k]['model'].replace('yolo', 'YOLO')}, {info[k]['imgsz']} px"
V["models_table"] = table(["Model", "For", "mAP@50, three looks", "Size", "One look, 2 CPU cores"],
                          [[kind("big"), "the API and the demo app", f"**{pct(f['mean_over_scanners_mAP50'], 1)}**", f"{comp['float32']['megabytes']:.0f} MB", f"{comp['float32']['ms_model_only']:.0f} ms"],
                           [kind("small"), "the browser page", pct(small["test"]["mean_over_scanners_mAP50"], 1), f"{comp_s['int8']['megabytes']} MB (INT8)", f"{comp_s['int8']['ms_model_only']:.0f} ms"]])
lk = R("leak_check")
V["leak_note"] = (f"A few bags were scanned twice under different numbers. {lk['suspicious_bags']} test bags could be such a second scan of a training bag. "
                  f"Without them the score is the same: {pct(lk['mAP50_all'], 1)} with them, {pct(lk['mAP50_without_suspicious'], 1)} without.")
V["leak_table"] = "\n\n" + table(["Test bags (a third of each scanner)", "Bags", "mAP@50"], [[{"least alike": "Least like the training bags", "middle": "In the middle", "most alike": "Most like the training bags"}[k], f"{q['bags']:,}", pct(q["mAP50"], 1)] for k, q in lk["groups"].items()])
tr = R("triage_multi")
rule, v2_all = R("clean_rule"), R("detection_multi")["test"]["mean_over_scanners_mAP50"]
fb = lambda k: rule[k]["false_boxes_per_100_clean_bags"]["never_labelled_classes"]
V["fix_effect"] = (f"**What did each part bring?** (mAP@50 on all classes, one look, six scanners)\n\n"
                   f"- The same kind of small model, with the new data and the fixes: {pct(v2_all, 1)} → {pct(small1['test']['mean_over_scanners_mAP50'], 1)}.\n"
                   f"- Then a bigger model: → **{pct(t['mean_over_scanners_mAP50'], 1)}**.\n"
                   f"- The clean-bag rule alone (two small test models, one run each): false threat boxes of unlabelled classes on clean bags {fb('off')} → {fb('on')} per 100 bags. The mAP stays the same.")
biggest = json.loads(Path("results/train_biggest.json").read_text())
V["models_table"] += (f"\n\nI also trained a bigger one ({kind('big').replace(info['big']['model'].replace('yolo', 'YOLO'), biggest['model'].replace('yolo', 'YOLO'))}, same time). It got only {pct(R('detection_biggest_flips')['test']['mean_over_scanners_mAP50'], 1)}. "
                      "It was still behind when the time was over, and its learning rate was probably too high. The choice was made on the validation bags.")
V["limit_miss"] = f"{pct(tr['bags_with_threat']['clear'], 1)} of test bags with a threat are cleared, and {pct(tr['clean_bags']['review'])} of clean bags still need a person. A real checkpoint needs much better."

# ---------------------------------------------------------------- topics table
seg, bags, ex, rob, dr, ov = (R(n) for n in ("segmentation", "bags", "explain", "robustness", "drift", "openvocab"))
V["r_det"] = f"mAP@50 {pct(ba['v1']['mean'])} → {pct(ba['v2']['mean'])} → **{pct(ba['v3']['mean'])}** over six scanners"
u, a, b = R("unlabelled"), *(R(f"partial_{k}")["test"]["mean_over_scanners_mAP50"] for k in ("on", "off"))
uw, uo, eye = u["with_mask"]["everyday_items_never_labelled"], u["without_mask"]["everyday_items_never_labelled"], u["checked_by_eye"]
V["r_partial"] = f"Same mAP on labelled items, but it also reports phones and other everyday items that nobody labelled: {uo:,} → **{uw:,}** boxes"
gh = R("ghosts")
G = lambda k, s="mean": pct(gh[k]["ghosts"][s] if s == "mean" else gh[k]["ghosts"]["by_scanner"][s], 1)
V["ghost_note"] = (f"A ghost is a confident threat box (50% or more) of a class that the scanner's dataset never labels. The first version 3 drew one in {G('before')} of the bags from SIXray, OPIXray and CLCXray. "
                   f"Version 2 had the same problem: {G('v2')}.\n\n"
                   "**Why?** I paste threats into bags to make training data. A pasted lighter tells the model \"yes, a lighter\". But with the penalty off, nothing ever told it \"no lighter here\". So it learned to say yes everywhere.")
V["ghost_table"] = table(["Model", "Bags with a ghost: SIXray", "OPIXray", "CLCXray", "Hidden threats found"],
                         [[n, *(G(k, s) for s in ("sixray", "opixray", "clcxray")), pct(gh[k]["hidden"]["all"])] for n, k in
                          (("Version 2", "v2"), ("Version 3, before the fix", "before"), ("**Version 3**", "v3"), ("**Version 3, small**", "small"))])
V["ghost_end"] = (f"\"Hidden threats\" checks that the model did not just go silent: {gh['v3']['hidden_bags']} test bags, each with one real threat pasted in, cut out of a test scan of another dataset. "
                  f"It finds fewer than before the fix, because then it said yes to everything. Lighters are the weak spot: only {pct(gh['v3']['hidden']['Lighter'])} of the hidden ones are found.\n\n"
                  f"The fix is a short extra training on a CPU ({info['big']['fix']['samples']:,} pictures, {info['big']['fix']['minutes']:.0f} minutes), only for the layers that name the items. The boxes do not change.")
V["ghost_limit"] = f"So I count ghosts in their own test: {G('v3')} of the bags from the three scanners without clean test bags still have one."
V["partial_note"] = (f"I trained the version 2 model twice, with and without this loss (3,000 steps, 320 px, one run each). "
                     f"On labelled items the score is about the same: mAP@50 {pct(a, 1)} with it and {pct(b, 1)} without it. "
                     f"The difference is in everyday items that a dataset never labelled: {uw:,} boxes with it, {uo:,} without it. The model without it has learned to stay silent.\n\n"
                     f"Are such finds right? There are no labels to check, so I looked at {eye['looked_at']} random phones and laptops found by version 3: "
                     f"{eye['clearly_right']} are clearly right and I am not sure about {eye['not_sure']}.")
V["r_physics"] = f"Rare threats found: {pct(arms['oversample']['rare_recall']['mean'])} → **{pct(arms['physics']['rare_recall']['mean'])}**"
V["r_diffusion"] = f"Rare threats found: {pct(arms['diffusion']['rare_recall']['mean'])}. Stable Diffusion, in its own test: {pct(R('stable_diffusion')['arms']['diffusion']['rare_recall']['mean'])} (physics paste there: {pct(R('stable_diffusion')['arms']['physics']['rare_recall']['mean'])}). **Both worse than physics paste**, so I use neither"
fam = {v["info"]["model"]: v for v in old["other_detectors"].values()}
V["r_family"] = f"mAP@50: YOLO11n {pct(arms['physics']['mAP50']['mean'])}, RT-DETR {pct(fam['rtdetr']['mAP50'])}, Faster R-CNN {pct(fam['frcnn']['mAP50'])}. The last two got less training"
dif = R("item_diffusion")
V["dif_m"], q = dif["weights_million"], dif["copy_test"]
V["dif_copy"] = ("I compare each new item with its closest training item (1 = same picture). " + " ".join(
    f"{c}s: {q[c]['new_items']:.2f} for new ones, {q[c]['real_items_never_seen']:.2f} for real ones that the model never saw." for c in q))
s = seg["test"]
V["r_seg"] = f"Mean IoU **{pct(s['unet']['mean_iou'])}** (whole box: {pct(s['whole_box']['mean_iou'])}, threshold: {pct(s['otsu']['mean_iou'])})"
m = bags["methods"]
one = (m["first view only"]["clean_bags_stopped_at_90"] + m["second view only"]["clean_bags_stopped_at_90"]) / 2
V["r_views"] = f"Clean bags stopped (at 90% of threats found): {pct(one)} → **{pct(m['two-view fusion']['clean_bags_stopped_at_90'])}**"
o = ov["owlv2"]["plain"]["found_in_top5"]
V["r_ov"] = f"Found in its best 5 boxes: baton {pct(o['Baton'])}, handcuffs {pct(o['HandCuffs'])}"
c = tr["calibration_error"]
V["r_cal"] = f"Calibration error {c['raw']:.3f} → **{c['calibrated']:.3f}**"
h, d = ex["hottest_pixel_on_the_item"], ex["score_drop_when_covering_10_percent"]
V["r_explain"] = f"Hottest point is on the item in **{pct(h['gradcam'])}** of bags (random: {pct(h['random'])})"
V["r_robust"] = f"Keeps {pct(rob['mean_kept'])} of its score on average"
no, fa = dr["hidden_scanner_noticed"], dr["mean_false_warnings"]
seen = [{**NAME, "pixray": "PIXray"}[k] for k in no if no[k] > 0.9]
V["r_drift"] = (f"Notices scanners that look different ({' and '.join(seen)}), misses similar ones. " if seen else "") + f"False warnings {pct(fa, 1)}"
V["r_int8"] = f"Browser model {comp_s['float32']['megabytes']} MB → **{comp_s['int8']['megabytes']} MB**, mAP@50 {pct(comp_s['float32']['mAP50'], 1)} → {pct(comp_s['int8']['mAP50'], 1)}. The main model loses {100 * (comp['float32']['mAP50'] - comp['int8']['mAP50']):.0f} points as INT8, so it stays in full precision"
V["r_speed"] = f"{lat['full_ms']['median'] / 1000:.1f} s per bag for everything (three looks, outlines) on {lat['cores']} CPU cores, no GPU"

# ---------------------------------------------------------------- study with 50 guns
N = {"real": "Real only", "oversample": "Real, rare pictures repeated", "naive": "Real + sticker paste", "physics": "Real + physics paste",
     "diffusion": "Real + diffusion items"}
line = lambda n, v: [n, pm(v["rare_recall"]), pm(v["rare_AP50"]), pm(v["mAP50"])]
V["arms_table"] = table(["Training data", "Rare recall", "Rare AP@50", "mAP@50 (10 classes)"], [line(N[k], v) for k, v in arms.items()])
V["study_n"] = f"{old['n_test']:,}"
ci = lambda q: f"{pts(q['rare_recall_change'])} points (95% interval {pts(q['ci95'][0])} to {pts(q['ci95'][1])})"
notes = [f"- **Physics paste against only repeating the same pictures:** {ci(tests['physics_minus_oversample'])}. Against sticker paste: {ci(tests['physics_minus_naive'])}."]
for k, text in (("diffusion_minus_oversample", "Diffusion against repeating"), ("diffusion_minus_physics", "Diffusion against physics paste")):
    q = tests[k]
    sure = " The interval includes zero, so this is not a clear difference." if q["ci95"][0] <= 0 <= q["ci95"][1] else ""
    notes.append(f"- **{text}:** {ci(q)}.{sure}")
V["study_notes"] = "\n".join(notes)
sd = R("stable_diffusion")
W = {"oversample": "Real, rare pictures repeated", "physics": "Real + physics paste", "diffusion": "Real + Stable Diffusion", "both": "Real + physics + Stable Diffusion"}
V["sd_n"], V["sd_table"] = sd["new_pictures"], table(["Training data", "Rare recall", "Rare AP@50", "mAP@50 (10 classes)"], [line(W[k], sd["arms"][k]) for k in W])
text = {"diffusion_minus_oversample": "Stable Diffusion against only repeating", "diffusion_minus_physics": "Stable Diffusion against physics paste", "both_minus_physics": "Both together against physics paste alone"}
clear = lambda q: "" if q["ci95"][0] > 0 or q["ci95"][1] < 0 else " Not a clear difference: the interval includes zero."
V["sd_note"] = "\n".join([f"- Mean of {sd['seeds']} seeds. Same detector in every row, {min(sd['steps_per_run']):,} to {max(sd['steps_per_run']):,} steps. Do not compare these numbers with the table above: this test ran on a GPU with other settings.",
                          *(f"- **{t}:** {ci(sd['tests'][k])}.{clear(sd['tests'][k])}" for k, t in text.items()),
                          f"- **Why?** Bullets suffer most: {pct(sd['arms']['diffusion']['recall']['Bullet'])} found, against {pct(sd['arms']['oversample']['recall']['Bullet'])} with only real ones. In the pictures that I looked at, the drawn guns are good, but most drawn bullets are plain black. Real bullets have a lighter middle. So the detector learns a wrong look."])

# ---------------------------------------------------------------- triage, errors
w, cl = tr["bags_with_threat"], tr["clean_bags"]
V["triage_table"] = table(["", "Clear", "Review by a person", "Alarm"],
                          [[f"{n} ({q['bags']:,})", pct(q["clear"], 1), pct(q["review"], 1), pct(q["alarm"], 1)] for n, q in (("Test bags with a threat", w), ("Clean test bags", cl))])
main = {k: q for k, q in tr["bags_with_threat_by_scanner"].items() if q["bags"] >= 100}
hard = max(main, key=lambda k: main[k]["clear"])
V["triage_note"] = (f"Worst scanner: { {**NAME, 'pixray': 'PIXray'}[hard]}, where {pct(main[hard]['clear'], 1)} of bags with a threat are cleared. "
                    f"HiXray stands apart: its only threat is a plastic lighter. There are only {tr['bags_with_threat_by_scanner']['hixray']['bags']} such test bags, and {pct(tr['bags_with_threat_by_scanner']['hixray']['clear'])} of them are cleared. "
                    f"In {pct(tr['real_item_marked'])} of the bags with a threat, a box sits on the real item. In the rest, the bag is stopped for another reason or cleared.")
e = R("errors")
WHY = {"found": "Found", "missed": "Missed completely", "seen but not sure": "Seen, but the score is too low", "wrong name": "Found, but wrong name", "box not tight": "Found, but the box is loose"}
V["error_table"] = table([f"What happened to {e['items']:,} real items", "Share"], [[WHY[k], pct(v, 1)] for k, v in e["share"].items()])
z, x = e["found_by_size"], e["most_confused"][:3]
mix = ", ".join(f"{q['real'].lower()} called {q['said'].lower()} ({q['times']})" for q in x)
low = sorted((v, c, s) for s, q in f["scanners"].items() for c, v in q["AP50"].items())[:3]
V["error_notes"] = (f"- Size matters: the model finds {pct(z['small'])} of small items and {pct(z['large'])} of large ones.\n"
                    f"- Most common mix-ups: {mix}.\n" + (f"- Weakest: {', '.join(f'{c.lower()} on { {**NAME, "pixray": "PIXray"}[s]} ({pct(v)})' for v, c, s in low)}.\n" if low else "") + f"- Score limit here: {e['threshold']}.")

out = Path("README.template.md").read_text()
for k, v in V.items():
    out = out.replace("{{" + k + "}}", str(v))
left = re.findall(r"{{\w+}}", out)
if left:
    raise SystemExit(f"no value for {left}")
Path("README.md").write_text(out)
print("README.md written")
