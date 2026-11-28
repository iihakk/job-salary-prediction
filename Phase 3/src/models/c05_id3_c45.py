"""ID3 and C4.5 decision trees (Lec 9-10) on the 7 categorical features themselves (one branch per value).

ID3 picks splits by information gain, C4.5 by gain ratio (removes the bias toward features with many
values, like job_title). prune=True applies Lec 10 reduced-error pruning on 20% of the training data.
"""
import _path  # noqa: F401
from common import load_data, run_experiment, SEED
from custom_models import MultiwayTree


def main(data=None):
    data = data or load_data()
    for crit, name in [("gain", "cls_id3"), ("gain_ratio", "cls_c45")]:
        run_experiment(name, "tree", "classification",
                       lambda min_samples_split, prune, c=crit: MultiwayTree(c, min_samples_split=min_samples_split,
                                                                             prune=prune, seed=SEED),
                       {"min_samples_split": [2, 20, 100], "prune": [False, True]}, data, features="categorical")


if __name__ == "__main__":
    main()
