"""Propensity score matching, following the R package ``MatchIt``.

``matchit()`` estimates propensity scores with a logistic regression and
performs nearest neighbour matching without replacement. The balance tables
use the same definitions as ``summary()`` of a ``matchit`` object.
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

__all__ = ["matchit", "MatchResult"]


def _wmean(x, w):
    return np.sum(w * x) / np.sum(w)


def _wvar(x, w):
    w = w / w.sum()
    mean = np.sum(w * x)
    if set(np.unique(x)) <= {0, 1}:
        return mean * (1 - mean)
    return np.sum(w * (x - mean) ** 2) / (1 - np.sum(w ** 2))


def _ecdf_diff(x, treat, w):
    """Mean and maximum distance between the weighted eCDFs of both groups."""
    w = w.astype(float).copy()
    for value in (0, 1):
        w[treat == value] /= w[treat == value].sum()
    order = np.argsort(x, kind="stable")
    signed = np.where(treat[order] == 1, w[order], -w[order])
    last = np.append(np.diff(x[order]) != 0, True)
    diff = np.abs(np.cumsum(signed))[last]
    return diff.mean(), diff.max()


class MatchResult:
    """Result of :func:`matchit`."""

    def __init__(self, formula, data, treat, covariates, distance, pairs, ratio):
        self.formula, self.data, self.ratio = formula, data, ratio
        self.treat_name, self.covariates = treat, covariates
        self.distance = distance
        self.pairs = pairs  # treated position -> list of control positions
        n = len(data)
        t = data[treat].to_numpy()
        weights, subclass = np.zeros(n), np.full(n, np.nan)
        for number, (i, controls) in enumerate(pairs.items(), 1):
            weights[i], subclass[i] = 1.0, number
            for j in controls:
                weights[j], subclass[j] = 1.0 / len(controls), number
        matched_controls = (weights > 0) & (t == 0)
        if matched_controls.any():  # control weights sum to the number of matched controls
            weights[matched_controls] *= matched_controls.sum() / weights[matched_controls].sum()
        self.weights, self.subclass = weights, subclass

    # ---- balance
    def _balance(self, matched):
        t = self.data[self.treat_name].to_numpy()
        variables = {"distance": self.distance}
        variables.update({c: self.data[c].to_numpy(dtype=float) for c in self.covariates})
        w = self.weights if matched else np.ones(len(t))
        rows = {}
        for name, x in variables.items():
            binary = set(np.unique(x)) <= {0, 1}
            m1, m0 = _wmean(x[t == 1], w[t == 1]), _wmean(x[t == 0], w[t == 0])
            sd = np.sqrt(_wvar(x[t == 1], np.ones((t == 1).sum())))
            row = {"Means Treated": m1, "Means Control": m0,
                   "Std. Mean Diff.": (m1 - m0) / sd}
            if binary:
                row.update({"Var. Ratio": np.nan, "eCDF Mean": abs(m1 - m0),
                            "eCDF Max": abs(m1 - m0)})
            else:
                mean, largest = _ecdf_diff(x, t, w)
                row.update({"Var. Ratio": _wvar(x[t == 1], w[t == 1]) / _wvar(x[t == 0], w[t == 0]),
                            "eCDF Mean": mean, "eCDF Max": largest})
            if matched:
                dist = [abs(x[i] - x[j]) for i, cs in self.pairs.items() for j in cs]
                row["Std. Pair Dist."] = np.mean(dist) / sd
            rows[name] = row
        return pd.DataFrame(rows).T

    def balance(self):
        """Balance tables before and after matching and the sample sizes."""
        t = self.data[self.treat_name].to_numpy()
        matched = self.weights > 0
        sizes = pd.DataFrame(
            {"Control": [(t == 0).sum(), (matched & (t == 0)).sum(), (~matched & (t == 0)).sum()],
             "Treated": [(t == 1).sum(), (matched & (t == 1)).sum(), (~matched & (t == 1)).sum()]},
            index=["All", "Matched", "Unmatched"])
        return self._balance(False), self._balance(True), sizes

    def summary(self):
        """Print the balance before and after matching."""
        before, after, sizes = self.balance()
        with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
            print(f"matchit: {self.formula}, nearest neighbour matching, ratio = {self.ratio}\n")
            print("Summary of Balance for All Data:")
            print(before.to_string(na_rep="."))
            print("\nSummary of Balance for Matched Data:")
            print(after.to_string(na_rep="."))
            print("\nSample Sizes:")
            print(sizes.to_string())

    def match_data(self):
        """The matched observations with ``distance``, ``weights``, ``subclass``."""
        out = self.data.copy()
        out["distance"], out["weights"] = self.distance, self.weights
        out["subclass"] = self.subclass
        out = out[self.weights > 0].copy()
        out["subclass"] = out["subclass"].astype(int)
        return out

    # ---- plots
    def plot(self, type="jitter"):
        """``"jitter"``: propensity scores of matched and unmatched units.
        ``"hist"``: histograms of the propensity scores before and after matching."""
        import matplotlib.pyplot as plt

        t = self.data[self.treat_name].to_numpy()
        matched, d = self.weights > 0, self.distance
        if type == "jitter":
            rng = np.random.default_rng(1)
            fig, ax = plt.subplots(figsize=(8, 5))
            groups = [("Unmatched Treated Units", (t == 1) & ~matched),
                      ("Matched Treated Units", (t == 1) & matched),
                      ("Matched Control Units", (t == 0) & matched),
                      ("Unmatched Control Units", (t == 0) & ~matched)]
            for level, (label, mask) in zip((4, 3, 2, 1), groups):
                ax.scatter(d[mask], level + rng.uniform(-0.25, 0.25, mask.sum()),
                           facecolors="none", edgecolors="black")
                ax.text(np.mean(ax.get_xlim()) if False else 0.5, level + 0.38, label,
                        ha="center", transform=ax.get_yaxis_transform())
            ax.set(yticks=[], ylim=(0.5, 4.8), xlabel="Propensity Score",
                   title="Distribution of Propensity Scores")
        elif type == "hist":
            fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True)
            bins = np.linspace(d.min(), d.max(), 11)
            panels = [("Raw Treated", t == 1, None), ("Matched Treated", (t == 1) & matched, self.weights),
                      ("Raw Control", t == 0, None), ("Matched Control", (t == 0) & matched, self.weights)]
            for ax, (title, mask, w) in zip(axes.ravel(), panels):
                ax.hist(d[mask], bins=bins, density=True, color="lightgrey", edgecolor="black",
                        weights=None if w is None else w[mask])
                ax.set(title=title, xlabel="Propensity Score", ylabel="Density")
            fig.tight_layout()
        else:
            raise ValueError("type must be 'jitter' or 'hist'")
        plt.show()


def matchit(formula, data, ratio=1):
    """Nearest neighbour propensity score matching.

    Parameters
    ----------
    formula : str
        ``"treatment ~ covariate1 + covariate2"``. The treatment is coded 0/1.
    data : pandas.DataFrame
    ratio : int
        Number of control units matched to each treated unit.

    The propensity score ("distance") is the predicted probability of a
    logistic regression. Treated units are processed from the highest to the
    lowest propensity score; each receives the closest control unit that is
    still available (matching without replacement).
    """
    data = data.reset_index(drop=True)
    model = smf.logit(formula, data=data).fit(disp=False)
    treat = formula.split("~")[0].strip()
    covariates = [term for term in model.model.exog_names if term != "Intercept"]
    distance = np.asarray(model.predict(data))
    t = data[treat].to_numpy()

    treated = np.flatnonzero(t == 1)
    treated = treated[np.argsort(-distance[treated], kind="stable")]
    available = list(np.flatnonzero(t == 0))
    pairs = {i: [] for i in np.flatnonzero(t == 1)}
    for _ in range(ratio):
        for i in treated:
            if not available:
                break
            gaps = np.abs(distance[available] - distance[i])
            pairs[i].append(available.pop(int(np.argmin(gaps))))
    pairs = {i: controls for i, controls in pairs.items() if controls}
    return MatchResult(formula, data, treat, covariates, distance, pairs, ratio)
