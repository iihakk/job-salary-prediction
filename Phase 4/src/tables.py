"""LaTeX tables and the numbers used in the Phase IV report, all read from results/ (and Phase III results).

tables/tab_study.tex     the network experiments (CV R^2, RMSE and MAE in k$)
tables/tab_choice.tex    random forest against the designed network on the success criteria
report/numbers.tex       \\newcommand definitions for numbers that appear inside the text and figures
results/facts.json       every number quoted in the report, for checking the prose
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

TAB = data.ROOT / "tables"
R = data.RESULTS
P3R = data.PHASE3 / "results"


def k(usd):
    return f"{usd / 1000:.1f}"


def row(df, label):
    r = df[df.label == label]
    assert len(r) == 1, label
    return r.iloc[0]


def linear_cv():
    d = data.variant("onehot")
    out = []
    for f in range(5):
        tr, va = d["folds"] != f, d["folds"] == f
        m = LinearRegression(fit_intercept=False).fit(d["Xtr"][tr], d["ytr"][tr])
        out.append(data.metrics(d["ytr"][va], m.predict(d["Xtr"][va])))
    return pd.DataFrame(out).mean()


def main():
    TAB.mkdir(exist_ok=True)
    arch, arch2 = pd.read_csv(R / "arch.csv"), pd.read_csv(R / "arch2.csv")
    loss, training = pd.read_csv(R / "loss.csv"), pd.read_csv(R / "training.csv")
    inputs, inputs2 = pd.read_csv(R / "inputs.csv"), pd.read_csv(R / "inputs2.csv")
    forest = pd.read_csv(R / "forest_cv.csv")
    f_oh, f_emb = forest[forest.variant == "onehot"], forest[forest.variant == "emb"]
    lin = linear_cv()
    design = json.load(open(R / "design.json"))
    cv = pd.read_csv(R / "final_cv.csv")
    test = json.load(open(R / "final_test.json"))
    drift = json.load(open(R / "final_drift.json"))
    unseen = pd.read_csv(R / "unseen_titles.csv")
    rng = pd.read_csv(R / "range.csv").groupby("method").mean(numeric_only=True)
    p3_rf = json.load(open(P3R / "reg_random_forest.json"))
    p3_serv = {s["name"]: s for s in json.load(open(P3R / "serving.json"))["serving"]}["reg_random_forest"]
    p3_top = json.load(open(P3R / "top3_analysis.json"))
    p3_rf_runs = {r["key"]: r for r in p3_top["runs"] if r["name"] == "reg_random_forest" and r["key"] != "seeds"}
    p3_rf_seeds = [r["score"] for r in p3_top["runs"] if r["name"] == "reg_random_forest" and r["key"] == "seeds"]

    for a in (arch, arch2):
        a[["size", "act"]] = a.label.str.split(" ", n=1, expand=True)
    best = {"relu": arch[arch.act == "relu"].sort_values("cv_r2").iloc[-1],
            "tanh": arch2[arch2.act == "tanh"].sort_values("cv_r2").iloc[-1],
            "sigmoid": arch2[arch2.act == "sigmoid"].sort_values("cv_r2").iloc[-1]}
    n = len(design["seeds"])
    ens = cv[cv.networks == n]
    ens_fold = ens.groupby("fold").r2.mean()
    single = cv[cv.networks == 1]

    def line(name, r):
        return f"{name} & {r.cv_r2:.3f} & {k(r.rmse_usd)} & {k(r.mae_usd)} \\\\"

    def head(text):
        return f"\\addlinespace[2pt]\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{text}}}}} \\\\"

    rows = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule", "Setting & CV $R^2$ & RMSE & MAE \\\\", "\\midrule",
            "\\multicolumn{4}{@{}l}{\\emph{Phase III models, for reference}} \\\\",
            f"Random forest & {f_oh.r2.mean():.3f} & {k(f_oh.rmse_usd.mean())} & {k(f_oh.mae_usd.mean())} \\\\",
            f"Linear regression & {lin.r2:.3f} & {k(lin.rmse_usd)} & {k(lin.mae_usd)} \\\\",
            head("Activation (best hidden size, own settings)"),
            line(f"Sigmoid ({best['sigmoid']['size'].replace('+', ' + ')} units)", best["sigmoid"]),
            line(f"Tanh ({best['tanh']['size'].replace('+', ' + ')} units)", best["tanh"]),
            line(f"ReLU ({best['relu']['size'].replace('+', ' + ')} units)", best["relu"]),
            head("Loss function"),
            line("Squared error on log salary", row(loss, "squared error, log salary")),
            line("Huber on log salary", row(loss, "Huber (delta 1), log salary")),
            line("Absolute error on log salary", row(loss, "absolute error, log salary")),
            line("Squared error on dollars", row(loss, "squared error, dollars")),
            line("Absolute error on dollars", row(loss, "absolute error, dollars")),
            head("Training settings"),
            line("Weight decay 0", row(training, "weight decay 0")),
            line("Weight decay 0.001", row(training, "weight decay 0.001")),
            line("Weight decay 0.01", row(training, "weight decay 0.01")),
            line("Dropout 0.3", row(training, "dropout 0.3")),
            line("Learning rate 0.0003", row(training, "learning rate 0.0003")),
            line("Learning rate 0.003", row(training, "learning rate 0.003")),
            line("Batch size 64", row(training, "batch size 64")),
            line("Batch size 1024", row(training, "batch size 1024")),
            line("SGD with momentum", row(training, "SGD with momentum, lr 0.01")),
            line("Plain SGD", row(training, "plain SGD, lr 0.05")),
            head("Inputs and weights"),
            line("Title as text embedding", row(inputs, "title embedding (427)")),
            line("Title one-hot and embedding", row(inputs, "one-hot + embedding (559)")),
            line("Embedding standardised", row(inputs2, "title embedding, standardised (427)")),
            line("Newest year weighted $\\times 2$", row(inputs, "one-hot, newest year weighted x2")),
            line("Newest year weighted $\\times 4$", row(inputs, "one-hot, newest year weighted x4")),
            head("Random forest with the text embedding"),
            f"Random forest & {f_emb.r2.mean():.3f} & {k(f_emb.rmse_usd.mean())} & {k(f_emb.mae_usd.mean())} \\\\",
            head("Designed model"),
            f"{n} networks averaged & {ens.groupby('group').r2.mean().mean():.3f} & {k(ens.rmse_usd.mean())} & {k(ens.mae_usd.mean())} \\\\",
            "\\bottomrule", "\\end{tabular}"]
    (TAB / "tab_study.tex").write_text("\n".join(rows) + "\n")

    # ---------- choice table ----------
    un = unseen.groupby(["model", "variant"]).r2.mean()
    single_test = np.array(list(test["single_test_r2"].values()))
    fo, fe = f_oh.set_index("fold").r2, f_emb.set_index("fold").r2
    won_oh = int((ens_fold > fo).sum())
    won_emb = int((ens_fold > fe).sum())
    crow = ["\\begin{tabular}{@{}lrr@{}}", "\\toprule", "Criterion & Random forest & Network \\\\", "\\midrule",
            f"CV $R^2$, one-hot titles & {fo.mean():.3f} & {row(inputs, 'title one-hot (175 columns)').cv_r2:.3f} \\\\",
            f"CV $R^2$, title embedding & {fe.mean():.3f} & {ens.groupby('group').r2.mean().mean():.3f} \\\\",
            f"Folds won, same inputs (of 5) & 0 & {won_emb} \\\\",
            f"Test $R^2$ & {p3_rf['test']['r2']:.3f} ({p3_rf_runs['emb']['score']:.3f}) & {test['ensemble_test']['r2']:.3f} \\\\",
            f"Test RMSE (k\\$) & {k(p3_rf['test']['rmse_usd'])} & {k(test['ensemble_test']['rmse_usd'])} \\\\",
            f"Class within one & {p3_rf['test']['binned_within_one']:.3f} & {test['ensemble_test']['within_one']:.3f} \\\\",
            f"Seeds, worst / best test $R^2$ & {min(p3_rf_seeds):.3f} / {max(p3_rf_seeds):.3f} & {test['ensemble_groups_min']:.3f} / {test['ensemble_groups_max']:.3f} \\\\",
            f"Test on 2025 & {p3_rf_runs['drift']['score']:.3f} & {drift['train_2020_2024_test_2025']['r2']:.3f} \\\\",
            f"Unseen titles, one-hot & {un[('forest', 'onehot')]:.3f} & {un[('network', 'onehot')]:.3f} \\\\",
            f"Unseen titles, embedding & {un[('forest', 'emb')]:.3f} & {un[('network', 'emb')]:.3f} \\\\",
            f"Full refit (s) & {p3_rf['fit_seconds']:.0f} & {test['ensemble_refit_seconds_one_core']:.0f} \\\\",
            f"Predict one row (ms) & {p3_serv['latency_ms']:.1f} & {test['latency_ms']:.1f} \\\\",
            f"Model size (MB) & {p3_serv['size_mb']:.1f} & {test['size_mb']:.1f} \\\\",
            "Explanation & importances & closest titles \\\\",
            "\\bottomrule", "\\end{tabular}"]
    (TAB / "tab_choice.tex").write_text("\n".join(crow) + "\n")

    # ---------- typed titles ----------
    demo_t = json.load(open(R / "title_demo.json"))["typed_titles"]
    keep = ["Data Scientist", "data scientist", "Sr. Data Scientist", "Generative AI Researcher", "Machne Learning Enginer", "Chef", "asdfgh"]
    trow = ["\\begin{tabular}{@{}llrr@{}}", "\\toprule", "Typed title & Closest known title & Sim. & Estimate \\\\", "\\midrule"]
    for t in keep:
        d_ = next(x for x in demo_t if x["typed"] == t)
        flag = "$^{*}$" if d_["notes"] else ""
        trow.append(f"{t} & {d_['closest']} & {d_['similarity']:.2f}{flag} & \\${d_['salary_usd'] // 1000}k \\\\")
    trow += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "tab_titles.tex").write_text("\n".join(trow) + "\n")

    # ---------- numbers for the text ----------
    facts = {
        "forest_cv_onehot": fo.mean(), "forest_cv_onehot_folds": fo.round(4).tolist(), "forest_cv_emb": fe.mean(),
        "forest_cv_emb_folds": fe.round(4).tolist(), "linear_cv": float(lin.r2),
        "best_by_activation": {a: {"size": b["size"], "cv_r2": float(b.cv_r2)} for a, b in best.items()},
        "relu_range_over_sizes": [float(arch[arch.act == "relu"].cv_r2.min()), float(arch[arch.act == "relu"].cv_r2.max())],
        "relu_16": float(row(arch, "16 relu").cv_r2), "relu_16_params": int(row(arch, "16 relu").params),
        "sigmoid_default_range": [float(arch[arch.act == "sigmoid"].cv_r2.min()), float(arch[arch.act == "sigmoid"].cv_r2.max())],
        "tanh_default_range": [float(arch[arch.act == "tanh"].cv_r2.min()), float(arch[arch.act == "tanh"].cv_r2.max())],
        "identity_net": float(row(arch, "64 identity").cv_r2),
        "net_onehot": {"cv_r2": float(row(inputs, "title one-hot (175 columns)").cv_r2),
                       "folds": [float(row(inputs, "title one-hot (175 columns)")[f"fold{i}"]) for i in range(5)]},
        "net_emb_single": {"cv_r2": float(single.groupby("group").r2.mean().mean()),
                           "seed_min": float(single.groupby("group").r2.mean().min()), "seed_max": float(single.groupby("group").r2.mean().max())},
        "net_emb_ensemble": {"n": n, "cv_r2": float(ens.groupby("group").r2.mean().mean()), "folds": ens_fold.round(4).tolist(),
                             "fold_sd": float(ens_fold.std(ddof=0)), "group_min": float(ens.groupby("group").r2.mean().min()),
                             "group_max": float(ens.groupby("group").r2.mean().max()), "rmse_usd": float(ens.rmse_usd.mean()),
                             "mae_usd": float(ens.mae_usd.mean())},
        "ensemble_size_cv": {int(kk): float(v) for kk, v in cv.groupby(["networks", "group"]).r2.mean().groupby("networks").mean().items()},
        "ensemble_size_cv_sd": {int(kk): float(v) for kk, v in cv.groupby(["networks", "group"]).r2.mean().groupby("networks").std().fillna(0).items()},
        "ensemble_minus_forest_emb_folds": (ens_fold - fe).round(4).tolist(), "ensemble_minus_forest_onehot_folds": (ens_fold - fo).round(4).tolist(),
        "net_onehot_minus_forest_onehot_folds": [round(float(row(inputs, "title one-hot (175 columns)")[f"fold{i}"]) - fo[i], 4) for i in range(5)],
        "folds_won_vs_forest_emb": won_emb, "folds_won_vs_forest_onehot": won_oh,
        "test": test, "drift": drift, "unseen": {f"{m}_{v}": float(x) for (m, v), x in un.items()},
        "range": rng.round(4).to_dict(), "design": design,
        "phase3_forest": {"test": p3_rf["test"], "fit_seconds": p3_rf["fit_seconds"], "size_mb": p3_serv["size_mb"],
                          "latency_ms": p3_serv["latency_ms"], "seeds": p3_rf_seeds, "drift": p3_rf_runs["drift"]["score"],
                          "emb_test": p3_rf_runs["emb"]["score"]},
    }
    # ---------- macros for the text ----------
    demo = json.load(open(R / "title_demo.json"))
    cls = json.load(open(R / "class_rule.json"))
    stage_files = ["arch", "actfair", "arch2", "loss", "training", "inputs", "inputs2"]
    configs = set()
    for st in stage_files:
        for _, r_ in pd.read_csv(R / f"{st}.csv").iterrows():
            configs.add((r_.variant, r_.config))
    n_fits = sum(len(pd.read_csv(R / f"{st}_runs.csv")) for st in stage_files)
    relu, sig0, tanh0 = arch[arch.act == "relu"], arch[arch.act == "sigmoid"], arch[arch.act == "tanh"]
    sig2, tanh2 = arch2[arch2.act == "sigmoid"], arch2[arch2.act == "tanh"]
    sizes = list(relu["size"])
    relu_wins = sum(relu.set_index("size").cv_r2[z] > max(sig2.set_index("size").cv_r2[z], tanh2.set_index("size").cv_r2[z]) for z in sizes)
    gap_oh = facts["net_onehot_minus_forest_onehot_folds"]
    gap_emb = facts["ensemble_minus_forest_emb_folds"]
    et = test["ensemble_test"]
    ens_cv = facts["net_emb_ensemble"]["cv_r2"]
    single_cv = facts["net_emb_single"]
    macros = {
        "numnets": n, "inputdim": 427, "embdim": 384, "otherdim": 43, "hiddenunits": design["net"]["hidden"][0],
        "servermb": f"{demo['embedder_mb_float32'] + test['size_mb']:.0f}", "embeddermb": f"{demo['embedder_mb_float32']:.0f}",
        "refitseconds": f"{test['ensemble_refit_seconds_one_core']:.0f}",
        "modellabel": "\\numnets{} networks, averaged",
        "nsettings": len(configs), "nfits": f"{n_fits:,}".replace(",", "{,}"),
        "relumin": f"{relu.cv_r2.min():.3f}", "relumax": f"{relu.cv_r2.max():.3f}", "relubest": f"{relu.cv_r2.max():.3f}",
        "sigmin": f"{sig2.cv_r2.min():.3f}", "sigmax": f"{sig2.cv_r2.max():.3f}", "tanhmin": f"{tanh2.cv_r2.min():.3f}", "tanhmax": f"{tanh2.cv_r2.max():.3f}",
        "sigdefmin": f"{sig0.cv_r2.min():.3f}", "tanhdefmax": f"{tanh0.cv_r2.max():.3f}",
        "sigsixteen": f"{sig2.set_index('size').cv_r2['16']:.3f}", "relusixteen": f"{relu.set_index('size').cv_r2['16']:.3f}",
        "reluwins": int(relu_wins), "identity": f"{facts['identity_net']:.3f}", "linearcv": f"{facts['linear_cv']:.3f}",
        "embz": f"{row(inputs2, 'title embedding, standardised (427)').cv_r2:.3f}",
        "unseennetonehot": f"{un[('network', 'onehot')]:.2f}", "unseennetemb": f"{un[('network', 'emb')]:.2f}",
        "unseenforestonehot": f"{un[('forest', 'onehot')]:.2f}", "unseenforestemb": f"{un[('forest', 'emb')]:.2f}",
        "onehotgapmin": f"{min(gap_oh):.3f}", "onehotgapmax": f"{max(gap_oh):.3f}",
        "embgapmin": f"{min(gap_emb):.3f}", "embgapmax": f"{max(gap_emb):.3f}",
        "forestemb": f"{fe.mean():.3f}", "enscv": f"{ens_cv:.3f}", "enstest": f"{et['r2']:.3f}", "enstestrmse": k(et["rmse_usd"]),
        "enstestmae": k(et["mae_usd"]), "cvgap": f"{ens_cv - fe.mean():.3f}", "cvgapold": f"{ens_cv - fo.mean():.3f}",
        "enssize": f"{test['size_mb']:.1f}", "enslatency": f"{test['latency_ms']:.1f}",
        "singletestmin": f"{test['single_test_r2_min']:.3f}", "singletestmax": f"{test['single_test_r2_max']:.3f}",
        "enstestmin": f"{test['ensemble_groups_min']:.3f}", "enstestmax": f"{test['ensemble_groups_max']:.3f}",
        "ensparams": f"{test['params_per_network']:,}".replace(",", "{,}"), "ensparamsk": f"{test['params_per_network'] / 1000:.0f}",
        "ensgain": f"{ens_cv - single_cv['cv_r2']:.3f}",
        "onelayeremb": f"{row(inputs2, 'embedding, 256 units, dropout 0').cv_r2:.3f}",
        "twolayeremb": f"{row(inputs2, 'embedding, 256+128 units, dropout 0').cv_r2:.3f}",
        "smallemb": f"{row(inputs2, 'embedding, 64 units, dropout 0').cv_r2:.3f}",
        "dropemb": f"{row(inputs2, 'embedding, 256 units, dropout 0.3').cv_r2:.3f}",
        "epochs": f"{row(inputs2, 'embedding, 256 units, dropout 0').epochs:.0f}",
        "singlecv": f"{single_cv['cv_r2']:.3f}", "singlecvmin": f"{single_cv['seed_min']:.3f}", "singlecvmax": f"{single_cv['seed_max']:.3f}",
        "enscvmin": f"{facts['net_emb_ensemble']['group_min']:.4f}", "enscvmax": f"{facts['net_emb_ensemble']['group_max']:.4f}",
        "threecv": f"{facts['ensemble_size_cv'][3]:.3f}", "tencv": f"{facts['ensemble_size_cv'][10]:.3f}",
        "factorlow": f"{test['range_test']['factor_low_25']:.2f}", "factorhigh": f"{test['range_test']['factor_high_75']:.2f}",
        "testcover": f"{100 * test['range_test']['cover_25_75']:.1f}", "testcoverwide": f"{100 * test['range_test']['cover_10_90']:.1f}",
        "medabs": k(test["median_abs_error_usd"]), "withinone": f"{100 * et['within_one']:.1f}", "exactclass": f"{100 * et['binned_accuracy']:.1f}",
        "twooff": f"{100 * et['two_plus_off']:.1f}",
        "recalllow": f"{test['ensemble_recall'][0]:.2f}", "recalllm": f"{test['ensemble_recall'][1]:.2f}",
        "recallum": f"{test['ensemble_recall'][2]:.2f}", "recallhigh": f"{test['ensemble_recall'][3]:.2f}",
        "predhigh": f"{100 * test['ensemble_predicted_share'][3]:.0f}",
        "drift": f"{drift['train_2020_2024_test_2025']['r2']:.3f}",
        "mlacc": f"{100 * cls['test most likely']['accuracy']:.1f}", "mltwooff": f"{100 * cls['test most likely']['two_plus_off']:.1f}",
        "mlhigh": f"{cls['test most likely']['recall'][3]:.2f}", "chancehigh": f"{100 * cls['test high class: mean probability given to High']:.0f}",
        "embedms": f"{demo['embed_ms']:.0f}", "requestms": f"{demo['request_ms']:.0f}", "knowntitles": demo["known_titles"],
        "simpfive": f"{demo['nearest_other_title_similarity']['p05']:.2f}",
    }
    lines = [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in macros.items()]
    (data.ROOT / "report" / "numbers.tex").write_text("\n".join(lines).replace("\\\\", "\\") + "\n")
    facts["macros"] = {a: str(b) for a, b in macros.items()}
    json.dump(facts, open(R / "facts.json", "w"), indent=1, default=float)
    print(json.dumps({kk: v for kk, v in facts.items() if kk not in ("test", "design", "range")}, indent=1, default=float))


if __name__ == "__main__":
    main()
