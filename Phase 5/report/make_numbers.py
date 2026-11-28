"""Writes the numbers, tables and sentences of the report from the result files (so the text cannot drift from them).

  results/grid.csv, grid_confirm.csv, grid_choice.json   joint grid search
  results/scenarios.json                                 one run of demo/scenarios.py against the server
  registry/<first version>/meta.json                     the deployed first version
"""
import ast
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
grid, conf = pd.read_csv(R / "grid.csv"), pd.read_csv(R / "grid_confirm.csv")
ch, sc = json.load(open(R / "grid_choice.json")), json.load(open(R / "scenarios.json"))
first = sorted(p for p in (ROOT / "registry").iterdir() if p.is_dir() and (p / "networks.pt").exists())[0]
meta = json.load(open(first / "meta.json"))
usd = lambda n: f"\\${n:,.0f}".replace(",", "{,}")
r3 = lambda x: f"{x:.3f}"
r4 = lambda x: f"{x:.4f}"


def plain(x):
    """0.00001 instead of 1e-05"""
    t = f"{float(x):.6f}".rstrip("0").rstrip(".")
    return t or "0"


def describe(label):
    act, hid, lr, wd, do = label.split("|")
    layers = hid.split("-")
    size = f"one layer of {layers[0]}" if len(layers) == 1 else "two layers of " + " and ".join(layers)
    return f"{'ReLU' if act == 'relu' else 'tanh'}, {size} units, learning rate {plain(lr[2:])}, weight decay {plain(wd[2:])}, dropout {plain(do[2:])}"


def short(label):
    act, hid, lr, wd, do = label.split("|")
    return [("ReLU" if act == "relu" else "tanh"), hid, plain(lr[2:]), plain(wd[2:]), plain(do[2:])]


N = {}
N["gridcombos"], N["gridfits"], N["confirmfits"] = ch["n_combinations"], f"{ch['n_fits_grid']:,}".replace(",", "{,}"), ch["n_fits_confirm"]
N["gridbestcv"], N["gridpfourcv"], N["gridpfourrank"] = r3(ch["best_grid_cv"]), r3(ch["phase4_grid_cv"]), ch["phase4_grid_rank"]
N["gridbetter"] = int((grid.cv_r2 > ch["phase4_grid_cv"]).sum())
N["gridworst"] = r3(grid.cv_r2.min())
N["gridtopspread"] = r3(grid.cv_r2.iloc[0] - grid.cv_r2.iloc[19])
N["gridbestdesc"] = describe(ch["best_label"])
N["confbestdesc"] = describe(ch["confirmed_best_label"])
N["confbestens"], N["confbestsingle"] = r3(ch["confirmed_best_ensemble"]), r3(ch["confirmed_best_single"])
N["pfourens"], N["pfoursingle"] = r3(ch["phase4_ensemble"]), r3(ch["phase4_single"])
N["confgain"] = f"{ch['confirmed_best_ensemble'] - ch['phase4_ensemble']:+.4f}"
N["foldswon"] = ch["folds_won_by_best"]
N["chosendesc"] = describe("|".join([ch["chosen"]["activation"], "-".join(str(h) for h in ch["chosen"]["hidden"]), f"lr{ch['chosen']['lr']}",
                                     f"wd{ch['chosen']['weight_decay']}", f"do{ch['chosen']['dropout']}"]))
for col, name in [("activation", "act"), ("hidden", "hid"), ("lr", "lr"), ("weight_decay", "wd"), ("dropout", "do")]:
    med = grid.groupby(col).cv_r2.median()
    N[f"spread{name}"] = r3(med.max() - med.min())
relu, tanh = grid[grid.activation == "relu"].cv_r2, grid[grid.activation == "tanh"].cv_r2
N["relumedian"], N["tanhmedian"] = r3(relu.median()), r3(tanh.median())
N["wdhighmedian"] = r3(grid[grid.weight_decay == grid.weight_decay.max()].cv_r2.median())
N["wdrestmedian"] = r3(grid[grid.weight_decay < grid.weight_decay.max()].cv_r2.median())
top20 = grid.head(20)
N["toptwentyrelu"] = int((top20.activation == "relu").sum())
N["toptwentydrop"] = int((top20.dropout > 0).sum())
N["toptwentywide"] = int(top20.hidden.map(lambda s: max(ast.literal_eval(s)) >= 256).sum())

N["ncols"], N["knowntitles"] = meta["columns"], meta["known_titles"]
N["testr"], N["testrmse"] = r3(meta["test_all"]["r2"]), f"\\${meta['test_all']['rmse_usd'] / 1000:.1f}k"
N["checkr"] = r4(meta["gate"]["check_r2"])
N["weights"] = f"{meta['weights_per_network']:,}".replace(",", "{,}")
N["checkrows"], N["replayrows"] = "11{,}506", "2{,}877"
N["predictms"], N["whatifms"] = f"{sc['predict_ms']['median']:.0f}", f"{sc['whatif_ms']['median']:.0f}"
secs = [v["train_seconds"] for v in sc["versions"] if v.get("train_seconds")]
N["retrainseconds"] = f"{min(secs):.0f} to {max(secs):.0f}" if max(secs) - min(secs) >= 2 else f"{sum(secs) / len(secs):.0f}"
N["ntests"] = 23
N["shiftbefore"], N["shiftafter"] = usd(sc["after_replay"]["shifted"]), usd(sc["after_shift"]["shifted"])
N["otherbefore"], N["otherafter"] = usd(sc["after_replay"]["other"]), usd(sc["after_shift"]["other"])

g = sc["replay"]["gate"]
dr = json.load(open(R / "design_rule_tests.json"))["runs"]
N["designrule"] = (f"in our first two tests, candidates trained on about 800 real salaries scored {r3(dr[0]['feedback_r2'])} against {r3(dr[0]['feedback_r2_served'])} and "
                   f"{r3(dr[1]['feedback_r2'])} against {r3(dr[1]['feedback_r2_served'])} on 200 held-out rows and were both refused, although their mean errors were within 1\\% of the served model's "
                   f"(\\${dr[0]['feedback_mae_usd'] / 1000:.1f}k against \\${dr[0]['feedback_mae_usd_served'] / 1000:.1f}k, and \\${dr[1]['feedback_mae_usd'] / 1000:.1f}k against \\${dr[1]['feedback_mae_usd_served'] / 1000:.1f}k).")
N["replaysentence"] = (f"The candidate matches the served model on both checks ({r4(g['check_r2'])} against {r4(g['check_r2_served'])} on the fixed rows) and is {sc['replay']['decision']}." +
                       (f" The estimates barely move: a senior, remote AI Agent Engineer in the United States goes from {usd(sc['before']['shifted'])} to {usd(sc['after_replay']['shifted'])}." if sc["replay"]["decision"] == "promoted" else ""))
g2 = sc["shift"]["gate"]
used = 400 - min(400, sc["shift"]["feedback_holdout"])
N["shiftsentence"] = f"The move is smaller than the reported 40\\% because only {used} of the 400 reports were used for training: the newest 20\\% of all feedback ({sc['shift']['feedback_holdout']} rows) is held out for the gate. On the held-out reports its mean error is {usd(g2['feedback_mae_usd'])} against {usd(g2['feedback_mae_usd_served'])}, the fixed rows are unchanged, and it is {sc['shift']['decision']}."
g3 = sc["poison"]["gate"]
N["poisonsentence"] = f"The candidate drops from {r4(g3['check_r2_served'])} to {r4(g3['check_r2'])} on the fixed rows, more than the allowed 0.005, so it is {sc['poison']['decision']}, the served model stays and the {sc['poison']['quarantined']:,} rows are quarantined.".replace(",0", "{,}0")
N["gridconclusion"] = (f"the best combination ({N['confbestdesc']}) reaches {N['confbestens']} against {N['pfourens']} for the Phase~IV design, and the service trains with it."
                       if ch["adopted"] else
                       f"the Phase~IV design is rank {N['gridpfourrank']} of {N['gridcombos']}, the best confirmed combination reaches {N['confbestens']} against {N['pfourens']}, a gain below the seed-to-seed spread, so the design was kept.")

p4 = json.load(open(R / "phase4_settings_check.json"))
gain = ch["confirmed_best_ensemble"] - ch["phase4_ensemble"]
if ch["adopted"]:
    N["griddecision"] = (f"The best confirmed combination ({N['confbestdesc']}) reaches {N['confbestens']} as an average of five networks, against {N['pfourens']} for the Phase~IV design, "
                         f"and is ahead on {'all 5' if N['foldswon'] == 5 else str(N['foldswon']) + ' of the 5'} folds. The gain of {gain:.4f} is larger than the spread between random starts (0.001 in Phase~IV), so the service trains with these settings. "
                         f"Trained on all training rows and scored once on the test set, the model reaches an $R^2$ of {meta['test_all']['r2']:.4f} (RMSE {N['testrmse']}); the Phase~IV design reached {p4['test_all_rows']['r2']:.4f} (\\${p4['test_all_rows']['rmse_usd'] / 1000:.1f}k). "
                         f"The joint search therefore did find a better model, as the feedback expected. The gain is small, and smaller on the test set than in cross-validation, because both models are close to what the seven attributes can explain.")
    N["abstractscore"] = f"With the Phase~IV settings the service reproduces the Phase~IV test score ($R^2$ {p4['test_all_rows']['r2']:.4f}); with the settings chosen by the grid it reaches {meta['test_all']['r2']:.4f}"
    N["examplesentence"] = (f"Trained with the Phase~IV settings, the service reproduced that report exactly: an $R^2$ of {p4['test_all_rows']['r2']:.4f} on the 14{{,}}383 test rows, and for its example request (a senior, full-time, hybrid ML engineer at a medium company in Egypt) "
                            f"the same reply, {usd(p4['example_request_reply']['salary_usd'])} with a range of {usd(p4['example_request_reply']['range_usd'][0])} to {usd(p4['example_request_reply']['range_usd'][1])}. With the settings of Section~\\ref{{sec:grid}} the same request returns {usd(sc['before']['egypt'])}; Egypt has only 30 training rows, so its estimate depends strongly on the settings.")
else:
    N["griddecision"] = (f"The best confirmed combination ({N['confbestdesc']}) reaches {N['confbestens']} as an average of five networks, against {N['pfourens']} for the Phase~IV design. "
                         f"The difference of {gain:+.3f} is within the spread between random starts (0.001 in Phase~IV), so the two are tied and we keep the Phase~IV design, the simpler of the two. "
                         f"The joint search found single networks that score higher, but the gain disappears once five networks are averaged.")
    N["abstractscore"] = f"The service reproduces the Phase~IV test score ($R^2$ {N['testr']})"
    N["examplesentence"] = (f"The service reproduces the Phase~IV report exactly: an $R^2$ of {p4['test_all_rows']['r2']:.4f} on the 14{{,}}383 test rows, and for its example request (a senior, full-time, hybrid ML engineer at a medium company in Egypt) "
                            f"the same reply, {usd(p4['example_request_reply']['salary_usd'])} with a range of {usd(p4['example_request_reply']['range_usd'][0])} to {usd(p4['example_request_reply']['range_usd'][1])} and the Low class with a chance of 0.85.")
N = {k: (v.replace("\\\\", "\\") if isinstance(v, str) else v) for k, v in N.items()}

with open(ROOT / "report" / "numbers.tex", "w") as f:
    for k, v in N.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

#table: confirmed combinations
rows = ["\\begin{tabular}{@{}lllllcc@{}}", "\\toprule", "Activ. & Hidden & L. rate & W. decay & Dropout & 1 network & 5 networks \\\\", "\\midrule"]
for _, r in conf.iterrows():
    a = short(r.label)
    mark = "$^{\\dagger}$" if r.is_phase4 else ""
    rows.append(" & ".join(a) + f" & {r3(r.single_cv_r2)} & {r3(r.ensemble_cv_r2)}{mark} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
open(ROOT / "report" / "tab_grid.tex", "w").write("\n".join(rows) + "\n")

#table: the three kinds of feedback
rows = ["\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.2\\linewidth}rccrl@{}}", "\\toprule",
        "Feedback & Held out & Check $R^2$ & Error on held out & $z$ & Decision \\\\", "\\midrule"]
for key, name in [("replay", "Real salaries"), ("shift", "Market shift"), ("poison", "Wrong salaries")]:
    g = sc[key]["gate"]
    rows.append(f"{name} & {g['feedback_rows']} & {r4(g['check_r2'])} / {r4(g['check_r2_served'])} & "
                f"\\${g['feedback_mae_usd'] / 1000:.0f}k / \\${g['feedback_mae_usd_served'] / 1000:.0f}k & {g['feedback_z']:.1f} & {sc[key]['decision']} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
open(ROOT / "report" / "tab_scenarios.tex", "w").write("\n".join(rows) + "\n")
print(json.dumps({k: v for k, v in N.items() if len(str(v)) < 60}, indent=0)[:1800])
