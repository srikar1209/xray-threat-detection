"""Write README.md and reports/*.md from scripts/templates/*.md. The scores come from results/*.json."""
import json
import re
from pathlib import Path

R = lambda n: json.loads(Path(f"results/{n}.json").read_text())
pct = lambda v, d=0: f"{100 * v:.{d}f}%"
pts = lambda v: f"{100 * v:+.1f}"
pm = lambda m: f"{100 * m['mean']:.1f}% ± {100 * m['std']:.1f}"
bold = lambda *v: [f"**{x}**" for x in v]
NAME = {"pidray": "PIDray", "sixray": "SIXray", "opixray": "OPIXray", "clcxray": "CLCXray", "dvxray": "DvXray", "hixray": "HiXray", "pixray": "PIXray"}
SIX = list(NAME)[:6]


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|---" * len(head) + "|", *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


def interval(q):
    return f"{pts(q['rare_recall_change'])} points (95% interval {pts(q['ci95'][0])} to {pts(q['ci95'][1])})"


def unclear(q):
    return "" if q["ci95"][0] > 0 or q["ci95"][1] < 0 else " Not a clear difference: the interval includes zero."


V = {}
cfg = json.loads(Path("models/inspector.json").read_text())

# ---------------------------------------------------------------- data
data = R("data_v3")
V |= {"n_train": f"{data['total']['train']:,}", "n_test": f"{data['total']['test']:,}", "n_clean": f"{data['clean_training_bags']:,}",
      "n_train_v2": f"{R('data_v2')['total']['train']:,}", "leak_dv": f"{R('leaks')['dvxray_bags_in_two_public_splits']:,}", "leak_dv_all": f"{R('leaks')['dvxray_bags']:,}"}
rows = [[NAME[s], *(f"{data['bags'][s][k]:,}" for k in ("train", "val", "test"))] for s in NAME]
V["data_table"] = table(["Dataset", "Training", "Validation", "Test"], [*rows, bold("Total", *(f"{data['total'][k]:,}" for k in ("train", "val", "test")))])
V["labels_table"] = table(["Item", *NAME.values(), "Training boxes"], [[c, *("yes" if c in data["annotated"][s] else "" for s in NAME), f"{n:,}"] for c, n in data["train_boxes"].items()])
V["dropped_table"] = table(["Dropped from training", "Bags"], [["copy of a validation or test bag, " + NAME[k.split()[0]] if "near copy" in k else "turned or changed copies that came with the public SIXray files", f"{n:,}"]
                                                               for k, n in data["dropped_from_training"].items()])

# ---------------------------------------------------------------- detection
old, big, looks, small1, small = R("before_after"), R("detection_big"), R("detection_big_flips"), R("detection_small"), R("detection_small_flips")
t, f, mean = big["test"], looks["test"], "mean_over_scanners_mAP50"
V["v1_own"] = pct(old["v1"]["pidray"])
others = [old["v1"][s] for s in SIX if s != "pidray"]
V["v1_low"], V["v1_high"] = pct(min(others)), pct(max(others))
V["main_table"] = table(["Bags from", "Version 1", "Version 2", "Version 3"],
                        [*([NAME[s], pct(old["v1"][s]), pct(old["v2"][s]), f"**{pct(old['v3'][s])}**"] for s in SIX), bold("Mean", *(pct(old[k]["mean"]) for k in ("v1", "v2", "v3")))])
V["n_compare"], V["n_v1"], V["map_all"] = f"{old['test_bags']:,}", len(old["classes"]), pct(f[mean], 1)
V["pixray"] = pct(f["scanners"]["pixray"]["mAP50"])
rows = [[NAME[s], *(pct(old[k][s]) for k in ("v1", "v2", "v3")), pct(t["scanners"][s]["mAP50"]), pct(f["scanners"][s]["mAP50"])] for s in SIX]
rows.append(bold("Mean", *(pct(old[k]["mean"]) for k in ("v1", "v2", "v3")), pct(t[mean], 1), pct(f[mean], 1)))
rows.append(["PIXray", "", "", "", pct(t["scanners"]["pixray"]["mAP50"]), pct(f["scanners"]["pixray"]["mAP50"])])
V["full_table"] = table(["Bags from", "Version 1*", "Version 2*", "Version 3*", "Version 3, all its classes", "Same, three looks"], rows) + \
    f"\n\n\\* Only the {len(old['classes'])} items that version 1 knows, so the comparison is fair."
info = {k: R(f"train_{k}") for k in ("big", "small", "biggest")}
comp, comp_s, speed = R("compress"), R("compress_small"), R("speed")
kind = lambda k: f"{info[k]['model'].replace('yolo', 'YOLO')}, {info[k]['imgsz']} px"
V["models_table"] = table(["Model", "Used by", "mAP@50, three looks", "Size", "One look, 2 CPU cores"],
                          [[kind("big"), "the app and the API", f"**{pct(f[mean], 1)}**", f"{comp['float32']['megabytes']:.0f} MB", f"{comp['float32']['ms_model_only']:.0f} ms"],
                           [kind("small"), "the browser page", pct(small["test"][mean], 1), f"{comp_s['int8']['megabytes']} MB (INT8)", f"{comp_s['int8']['ms_model_only']:.0f} ms"]])
V["small_mb"] = comp_s["int8"]["megabytes"]
V["biggest_note"] = (f"I also trained {kind('biggest')} for the same time. It got only {pct(R('detection_biggest_flips')['test'][mean], 1)}. It was still behind when the time was over, "
                     "and its learning rate was probably too high. The choice was made on the validation bags.")
fix = info["big"]["fix"]
V["fix_note"] = f"{fix['samples']:,} pictures, {fix['minutes']:.0f} minutes on a CPU"
rule = R("clean_rule")
boxes = lambda k, g="never_labelled_classes": rule[k]["false_boxes_per_100_clean_bags"][g]
V["fix_effect"] = (f"- The same kind of small model, with the new data and the fixes: {pct(R('detection_v2')['test'][mean], 1)} → {pct(small1['test'][mean], 1)}.\n"
                   f"- Then a bigger model: → **{pct(t[mean], 1)}**.\n- Then three looks at each bag: → **{pct(f[mean], 1)}**.")
leak = R("leak_check")
V["leak_note"] = (f"A few bags were scanned twice under different numbers. {leak['suspicious_bags']} test bags could be such a second scan of a training bag. "
                  f"Without them the score is the same: {pct(leak['mAP50_all'], 1)} with them, {pct(leak['mAP50_without_suspicious'], 1)} without.")
V["leak_table"] = table(["Test bags (a third of each scanner)", "Bags", "mAP@50"],
                        [[{"least alike": "Least like the training bags", "middle": "In the middle", "most alike": "Most like the training bags"}[k], f"{q['bags']:,}", pct(q["mAP50"], 1)] for k, q in leak["groups"].items()])
e = R("errors")
WHY = {"found": "Found", "missed": "Missed completely", "seen but not sure": "Seen, but the score is too low", "wrong name": "Found, but wrong name", "box not tight": "Found, but the box is loose"}
V["error_table"] = table([f"What happened to {e['items']:,} real items", "Share"], [[WHY[k], pct(v, 1)] for k, v in e["share"].items()])
low = sorted((v, c, s) for s, q in f["scanners"].items() for c, v in q["AP50"].items())[:3]
V["weakest"] = ", ".join(f"{c.lower()} on {NAME[s]} ({pct(v)})" for v, c, s in low)
V["error_notes"] = (f"- Size matters: the model finds {pct(e['found_by_size']['small'])} of small items and {pct(e['found_by_size']['large'])} of large ones.\n"
                    f"- Most common mix-ups: {', '.join(f'''{q['real'].lower()} called {q['said'].lower()} ({q['times']})''' for q in e['most_confused'][:3])}.\n"
                    f"- Weakest items (AP@50): {V['weakest']}.\n- An item counts as found when its score is {e['threshold']} or more.")

# ---------------------------------------------------------------- partial labels, ghosts, clean bags
u, on, off = R("unlabelled"), *(R(f"partial_{k}")["test"][mean] for k in ("on", "off"))
uw, uo, eye = u["with_mask"]["everyday_items_never_labelled"], u["without_mask"]["everyday_items_never_labelled"], u["checked_by_eye"]
V["partial_note"] = (f"I trained the version 2 model twice, with and without this loss (3,000 steps, 320 px, one run each). On labeled items the score is about the same: mAP@50 {pct(on, 1)} with it, {pct(off, 1)} without it. "
                     f"The difference is in everyday items that nobody labeled: **{uw:,}** boxes with it, {uo:,} without it. The model without it has learned to stay silent.\n\n"
                     f"Are such finds right? There are no labels to check. So I looked at {eye['looked_at']} random phones and laptops found by version 3: {eye['clearly_right']} are clearly right, and I am not sure about {eye['not_sure']}.")
g = R("ghosts")
ghost = lambda k, s=None: pct(g[k]["ghosts"]["by_scanner"][s] if s else g[k]["ghosts"]["mean"], 1)
KIND = (("Version 2", "v2"), ("Version 3, before the fix", "before"), ("**Version 3**", "v3"), ("Version 3, small model", "small"))
V["ghost_table"] = table(["", "Bags with a ghost", "Hidden threats found"], [[n, *(bold(ghost(k), pct(g[k]["hidden"]["all"])) if k == "v3" else (ghost(k), pct(g[k]["hidden"]["all"])))] for n, k in KIND])
V["ghost_table_full"] = table(["Model", "SIXray bags with a ghost", "OPIXray", "CLCXray", "Mean", "Hidden threats found"],
                              [[n, *(ghost(k, s) for s in ("sixray", "opixray", "clcxray")), ghost(k), pct(g[k]["hidden"]["all"])] for n, k in KIND])
V["ghost_note"] = (f"A ghost is a sure box (50% or more) for a threat that the scanner's dataset never labels. The first version 3 drew one in **{ghost('before')}** of the bags from SIXray, OPIXray and CLCXray. Version 2 had the same problem: {ghost('v2')}.\n\n"
                   "**Why?** I paste threats into bags to make training pictures. A pasted lighter tells the model \"yes, a lighter\". But with the penalty off, nothing ever told it \"no lighter here\". So it learned to say yes everywhere.")
V["ghost_end"] = (f"**Hidden threats** check that the model did not just go silent: {g['v3']['hidden_bags']} test bags, each with one real threat pasted in, cut out of a test scan of another dataset. "
                  f"Version 3 finds fewer of them than before the fix, because before it said yes to everything. Lighters are the weak spot: only {pct(g['v3']['hidden']['Lighter'])} of the hidden ones are found.\n\n"
                  f"The fix is a short extra training ({V['fix_note']}), only for the layers that name the items. The boxes do not change.")
V["limit_ghost"] = f"Ghosts are rare now, not gone: {ghost('v3')} of the bags from the three scanners without clean test bags still have one."
V["clean_rule"] = (f"On a bag that is known to be clean, every threat box is wrong, also for classes that the dataset does not label. To see what this rule does alone, I trained two small test models, one run each. The score stays the same: mAP@50 {pct(rule['on']['mAP50'], 1)} with it, {pct(rule['off']['mAP50'], 1)} without it.")
V["clean_table"] = table([f"On {rule['on']['clean_bags']:,} clean test bags", "Without the rule", "With the rule"],
                         [["False boxes per 100 bags, classes nobody labeled", boxes("off"), f"**{boxes('on')}**"], ["False boxes per 100 bags, labeled classes", boxes("off", "labelled_classes"), f"**{boxes('on', 'labelled_classes')}**"]])

# ---------------------------------------------------------------- the study with 50 guns
rare, sd, dif, ov = (R(f"rare_items/{n}") for n in ("detection", "stable_diffusion", "item_diffusion", "open_vocab"))
arms, tests = rare["arms"], rare["rare_recall_tests"]
N = {"real": "Real only", "oversample": "Real, rare pictures repeated", "naive": "Real + sticker paste", "physics": "Real + physics paste", "diffusion": "Real + diffusion items"}
line = lambda n, v: [n, pm(v["rare_recall"]), pm(v["rare_AP50"]), pm(v["mAP50"])]
best = lambda rows, n: [bold(*r) if r[0] == n else r for r in rows]
HEAD = ["Training data", "Rare recall", "Rare AP@50", "mAP@50 (10 classes)"]
V["arms_table"], V["study_n"] = table(HEAD, best([line(N[k], v) for k, v in arms.items()], N["physics"])), f"{rare['n_test']:,}"
V["study_notes"] = "\n".join([f"- **Physics paste against repeating:** {interval(tests['physics_minus_oversample'])}. **Against sticker paste:** {interval(tests['physics_minus_naive'])}.",
                              *(f"- **{text}:** {interval(tests[k])}.{unclear(tests[k])}" for k, text in (("diffusion_minus_oversample", "Diffusion against repeating"), ("diffusion_minus_physics", "Diffusion against physics paste")))])
W = {"oversample": "Real, rare pictures repeated", "physics": "Real + physics paste", "diffusion": "Real + Stable Diffusion", "both": "Real + physics + Stable Diffusion"}
V["sd_n"], V["sd_table"] = sd["new_pictures"], table(HEAD, best([line(W[k], sd["arms"][k]) for k in W], W["physics"]))
r = lambda a, k: pct(a[k]["rare_recall"]["mean"]) if k in a else ""
V["rare_table"] = table(["Guns and bullets found", "Test 1: my small diffusion model", "Test 2: Stable Diffusion"],
                        [["Real pictures only", r(arms, "real"), ""], ["Real pictures, rare ones repeated", r(arms, "oversample"), r(sd["arms"], "oversample")], ["Real + sticker paste", r(arms, "naive"), ""],
                         bold("Real + physics paste", r(arms, "physics"), r(sd["arms"], "physics")), ["Real + pictures drawn by diffusion", r(arms, "diffusion"), r(sd["arms"], "diffusion")]])
V["sd_note"] = "\n".join([f"- Mean of {sd['seeds']} seeds. Same detector in every row, {min(sd['steps_per_run']):,} to {max(sd['steps_per_run']):,} steps. Do not compare these numbers with the first table: this test ran on a GPU with other settings.",
                          *(f"- **{text}:** {interval(sd['tests'][k])}.{unclear(sd['tests'][k])}" for k, text in (("diffusion_minus_oversample", "Stable Diffusion against repeating"),
                            ("diffusion_minus_physics", "Stable Diffusion against physics paste"), ("both_minus_physics", "Both together against physics paste alone"))),
                          f"- **Why?** Bullets suffer most: {pct(sd['arms']['diffusion']['recall']['Bullet'])} found, against {pct(sd['arms']['oversample']['recall']['Bullet'])} with only real ones. In the pictures that I looked at, the drawn guns are good, "
                          "but most drawn bullets are plain black. Real bullets have a lighter middle. So the detector learns a wrong look."])
q = dif["copy_test"]
V["dif_m"], V["dif_copy"] = dif["weights_million"], "I compare each new item with its closest training item (1 = same picture). " + " ".join(
    f"{c}s: {q[c]['new_items']:.2f} for new ones, {q[c]['real_items_never_seen']:.2f} for real ones that the model never saw." for c in q) + " So the new items are not copies."
fam = {v["info"]["model"]: v for v in rare["other_detectors"].values()}
V["family"] = table(["Detector, trained with physics paste", "Kind", "mAP@50"], [["YOLO11n", "one step", f"**{pct(arms['physics']['mAP50']['mean'])}**"], ["RT-DETR", "transformer", pct(fam["rtdetr"]["mAP50"])],
                                                                               ["Faster R-CNN", "two steps", pct(fam["frcnn"]["mAP50"])]]) + "\n\nThis is not a fair race: the last two got less training."
o = ov["owlv2"]["plain"]["found_in_top5"]
V["open_vocab"] = f"In its best five boxes it finds {pct(o['Baton'])} of the batons and {pct(o['HandCuffs'])} of the handcuffs ({ov['images']} bags)."

# ---------------------------------------------------------------- triage, two views, unknown scanners, live system
tr, bags, dr, live = R("triage"), R("bags"), R("drift"), R("live_check")
w, cl, by = tr["bags_with_threat"], tr["clean_bags"], tr["bags_with_threat_by_scanner"]
V["triage_bags"] = f"{w['bags'] + cl['bags']:,}"
V["triage_table"] = table(["", "Clear", "Review by a person", "Alarm"], [[f"{w['bags']:,} bags with a threat", pct(w["clear"], 1), pct(w["review"], 1), f"**{pct(w['alarm'], 1)}**"],
                                                                         [f"{cl['bags']:,} clean bags", f"**{pct(cl['clear'], 1)}**", pct(cl["review"], 1), pct(cl["alarm"], 1)]])
V["triage_scanner_table"] = table(["Bags with a threat from", "Bags", "Clear", "Review", "Alarm"], [[NAME[s], f"{v['bags']:,}", *(pct(v[k], 1) for k in ("clear", "review", "alarm"))] for s, v in by.items()])
V["triage_note"] = (f"In {pct(tr['real_item_marked'])} of the bags with a threat, a box sits on the real item. HiXray stands apart: its only threat is a plastic lighter. "
                    f"There are only {by['hixray']['bags']} such test bags, and {pct(by['hixray']['clear'])} of them are cleared.")
V["limit_miss"] = f"{pct(w['clear'], 1)} of the bags with a threat are cleared, and {pct(cl['review'])} of the clean bags still need a person."
V["ece_raw"], V["ece"], V["low"], V["high"] = f"{tr['calibration_error']['raw']:.3f}", f"{tr['calibration_error']['calibrated']:.3f}", pct(cfg["low"], 1), pct(cfg["high"])
m = bags["methods"]
stop = lambda k: m[k]["clean_bags_stopped_at_90"]
V["views_bags"] = f"{bags['test_bags']:,}"
V["views_table"] = table(["", "Clean bags stopped for nothing"], [["First picture only", pct(stop("first view only"), 1)], ["Second picture only", pct(stop("second view only"), 1)],
                                                                  ["The higher score of the two", pct(stop("either view (max)"), 1)], bold("Both joined by a small model", pct(stop("two-view fusion"), 1))])
V["drift_table"] = table(["Hidden scanner", "Noticed as unknown"], [[NAME[s], pct(v)] for s, v in dr["hidden_scanner_noticed"].items()])
V["drift_false"] = pct(dr["mean_false_warnings"], 1)
V |= {"live_bags": live["bags"], "live_same": pct(live["same_decision"]), "live_map": pct(live["mAP50_live"], 1), "live_study": pct(live["mAP50_study"], 1)}

# ---------------------------------------------------------------- other checks
seg, ex, rob = R("segmentation"), R("explain"), R("robustness")
s, hot, cover = seg["test"], ex["hottest_pixel_on_the_item"], ex["score_drop_when_covering_10_percent"]
V["seg_m"], V["seg_n"] = seg["weights_million"], f"{seg['train_outlines']:,}"
V["seg_table"] = table(["Method", "Mean IoU"], [["The whole box", pct(s["whole_box"]["mean_iou"])], ["Dark pixels in the box (Otsu)", pct(s["otsu"]["mean_iou"])], bold("U-Net", pct(s["unet"]["mean_iou"]))])
V["explain_bags"] = ex["bags"]
V["explain_table"] = table(["Test", "GradCAM", "Random"], [["The hottest point is on the item", f"**{pct(hot['gradcam'])}**", pct(hot["random"])],
                                                           ["The score drops by this much when I cover the hottest 10% of the bag", f"**{100 * cover['hot']:.0f} points**", f"{100 * cover['random']:.0f} points"]])
V["robust"], V["robust_clean"], V["robust_bags"] = pct(rob["mean_kept"]), pct(rob["clean"]), rob["bags"]
V["robust_table"] = table(["Damage", "Weak", "Medium", "Strong"], [[{"jpeg": "JPEG", "other colours": "Other colors"}.get(k, k.capitalize()), *map(pct, v)] for k, v in rob["damage"].items()])
V["int8_loss"] = f"{100 * (comp['float32']['mAP50'] - comp['int8']['mAP50']):.0f}"
V["int8_table"] = table(["Model", "Format", "Size", "One look", f"mAP@50 ({comp['bags']:,} bags)"],
                        [[kind(k), n, f"{c[j]['megabytes']} MB", f"{c[j]['ms_model_only']:.0f} ms", pct(c[j]["mAP50"], 1)] for k, c in (("big", comp), ("small", comp_s)) for n, j in (("full", "float32"), ("INT8", "int8"))])
V["speed"], V["cores"] = f"{speed['full_ms']['median'] / 1000:.1f} s", speed["cores"]
V["checks_table"] = table(["Check", "Result"], [
    ["Outlines: overlap with the real shape", f"**{pct(s['unet']['mean_iou'])}** (the whole box: {pct(s['whole_box']['mean_iou'])})"],
    ["Clean bags stopped for nothing, one picture", f"{pct(stop('first view only'), 1)} (first) or {pct(stop('second view only'), 1)} (second)"],
    ["Same, both pictures joined", f"**{pct(stop('two-view fusion'), 1)}**"],
    ["Honest scores: calibration error", f"{V['ece_raw']} → **{V['ece']}**"],
    ["GradCAM: hottest point is on the item", f"**{pct(hot['gradcam'])}** (random: {pct(hot['random'])})"],
    ["Noise, blur, darker picture, ...: score kept", f"**{V['robust']}** on average"],
    ["Model for the browser", f"{comp_s['float32']['megabytes']} MB → **{comp_s['int8']['megabytes']} MB**, same score"],
    ["New items from words only (OWLv2)", f"finds {pct(o['Baton'])} of batons, {pct(o['HandCuffs'])} of handcuffs"]])

# ---------------------------------------------------------------- write
used = set()
for src in sorted(Path("scripts/templates").glob("*.md")):
    text = src.read_text()
    keys = set(re.findall(r"{{(\w+)}}", text))
    if keys - set(V):
        raise SystemExit(f"{src.name}: no value for {sorted(keys - set(V))}")
    for k in keys:
        text = text.replace("{{" + k + "}}", str(V[k]))
    out = Path("README.md") if src.name == "README.md" else Path("reports") / src.name
    out.parent.mkdir(exist_ok=True)
    out.write_text(text)
    used |= keys
    print("written:", out)
if set(V) - used:
    print("not used:", sorted(set(V) - used))
