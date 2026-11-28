"""Bayesian network classifier (Lec 11). CPTs are learned by counting (parameter learning); the structure
is chosen the way Lec 11 suggests: start from domain knowledge, try several orderings / parent sets and
keep the best performing one (here: by cross-validated accuracy).

feature index: 0 work_year, 1 experience_level, 2 employment_type, 3 job_title, 4 employee_residence,
5 remote_ratio, 6 company_size; "C" is the salary class.
"""
import _path  # noqa: F401
from common import load_data, run_experiment, CAT_COLS
from custom_models import BayesNetClassifier

NB = {"C": [], 0: ["C"], 1: ["C"], 2: ["C"], 3: ["C"], 4: ["C"], 5: ["C"], 6: ["C"]}
STRUCTURES = {
    #S0: naive Bayes shape, every feature depends only on the class
    "S0_naive": NB,
    #S1: job title also depends on experience (senior / lead / head titles)
    "S1_title_exp": {**NB, 3: ["C", 1]},
    #S2: S1 + remote work depends on the country of residence
    "S2_plus_remote_res": {**NB, 3: ["C", 1], 5: ["C", 4]},
    #S3: S2 + titles change over the years
    "S3_plus_title_year": {**NB, 3: ["C", 1, 0], 5: ["C", 4]},
    #S4: causal order experience, residence -> salary -> title, remote, size, type, year
    "S4_causal": {1: [], 4: [], "C": [1, 4], 3: ["C", 1], 5: ["C", 4], 0: ["C"], 2: ["C"], 6: ["C"]},
}


def main(data=None):
    data = data or load_data()
    cards = [len(data["levels"][c]) for c in CAT_COLS]
    _, model = run_experiment("cls_bayesian_network", "probabilistic", "classification",
                              lambda structure, alpha: BayesNetClassifier(STRUCTURES[structure], alpha=alpha, cards=cards),
                              {"structure": list(STRUCTURES), "alpha": [0.5, 1.0, 2.0]}, data, features="categorical")
    print("parameters in the chosen network:", model.n_parameters())


if __name__ == "__main__":
    main()
