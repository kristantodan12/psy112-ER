"""Meta-analysis of continuous outcomes, following ``metacont()`` of the R
package ``meta`` (inverse variance method, REML estimate of the
between-study variance, Hedges' g for standardised mean differences)."""

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

__all__ = ["metacont", "MetaResult"]


def _pool(te, se, tau2=0.0):
    w = 1 / (se ** 2 + tau2)
    est = np.sum(w * te) / np.sum(w)
    return est, np.sqrt(1 / np.sum(w)), w


def _q(te, se, tau2=0.0):
    est, _, w = _pool(te, se, tau2)
    return np.sum(w * (te - est) ** 2)


def _reml(te, se):
    """Restricted maximum likelihood estimate of tau^2 (Fisher scoring)."""
    k, v = len(te), se ** 2
    if k < 2:
        return 0.0
    tau2 = max(0.0, np.var(te, ddof=1) - np.mean(v))
    for _ in range(1000):
        w = 1 / (v + tau2)
        est = np.sum(w * te) / np.sum(w)
        P = np.diag(w) - np.outer(w, w) / np.sum(w)
        step = (te @ P @ P @ te - np.trace(P)) / np.trace(P @ P)
        new = max(0.0, tau2 + step)
        if abs(new - tau2) < 1e-12:
            tau2 = new
            break
        tau2 = new
    return tau2


def _tau2_ci(te, se, level=0.95):
    """Q-profile confidence interval for tau^2 (Viechtbauer, 2007)."""
    k = len(te)
    if k < 3:
        return np.nan, np.nan
    alpha = 1 - level

    def solve(target):
        if _q(te, se, 0.0) < target:
            return 0.0
        upper = 1.0
        while _q(te, se, upper) > target:
            upper *= 2
        return optimize.brentq(lambda t: _q(te, se, t) - target, 0.0, upper)

    return (solve(stats.chi2.ppf(1 - alpha / 2, k - 1)),
            solve(stats.chi2.ppf(alpha / 2, k - 1)))


def _heterogeneity(te, se):
    k = len(te)
    Q, df = _q(te, se), k - 1
    out = {"Q": Q, "df": df, "pvalue": stats.chi2.sf(Q, df) if df > 0 else np.nan,
           "I2": np.nan, "I2.lower": np.nan, "I2.upper": np.nan,
           "H": np.nan, "H.lower": np.nan, "H.upper": np.nan}
    if df > 0:
        H = np.sqrt(Q / df)
        out["I2"], out["H"] = max(0.0, (Q - df) / Q) if Q > 0 else 0.0, max(1.0, H)
        if k > 2:  # Higgins & Thompson (2002)
            if Q > k:
                se_log = 0.5 * (np.log(Q) - np.log(df)) / (np.sqrt(2 * Q) - np.sqrt(2 * k - 3))
            else:
                se_log = np.sqrt(1 / (2 * (k - 2)) * (1 - 1 / (3 * (k - 2) ** 2)))
            z = stats.norm.ppf(0.975)
            lower, upper = (max(1.0, np.exp(np.log(H) + s * z * se_log)) for s in (-1, 1))
            out.update({"H.lower": lower, "H.upper": upper,
                        "I2.lower": (lower ** 2 - 1) / lower ** 2,
                        "I2.upper": (upper ** 2 - 1) / upper ** 2})
    return out


def _p(p):
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


class MetaResult:
    """Result of :func:`metacont`.

    Attributes: ``studies`` (per-study table), ``TE_common``, ``seTE_common``,
    ``TE_random``, ``seTE_random``, ``tau2``, ``heterogeneity`` and, with
    subgroups, ``subgroups``.
    """

    def __init__(self, studies, sm, subgroup=None):
        self.sm, self.subgroup_name = sm, subgroup
        te, se = studies["TE"].to_numpy(), studies["seTE"].to_numpy()
        self.k = len(te)
        self.TE_common, self.seTE_common, w_common = _pool(te, se)
        self.tau2 = _reml(te, se)
        self.tau2_ci = _tau2_ci(te, se)
        self.TE_random, self.seTE_random, w_random = _pool(te, se, self.tau2)
        self.heterogeneity = _heterogeneity(te, se)
        z = stats.norm.ppf(0.975)
        studies = studies.copy()
        studies["lower"], studies["upper"] = te - z * se, te + z * se
        studies["w.common"] = 100 * w_common / w_common.sum()
        studies["w.random"] = 100 * w_random / w_random.sum()
        self.studies = studies
        # prediction interval (t distribution with k - 1 degrees of freedom)
        self.prediction = (np.nan, np.nan)
        if self.k > 1:
            half = stats.t.ppf(0.975, self.k - 1) * np.sqrt(self.seTE_random ** 2 + self.tau2)
            self.prediction = (self.TE_random - half, self.TE_random + half)
        self.subgroups = None
        if subgroup is not None:
            self.subgroups = {level: MetaResult(part.drop(columns=["lower", "upper", "w.common", "w.random"]), sm)
                              for level, part in studies.groupby(subgroup, sort=False)}

    # ---- text output
    def _pooled_rows(self):
        z = stats.norm.ppf(0.975)
        rows = []
        for label, est, se in (("Common effect model", self.TE_common, self.seTE_common),
                               ("Random effects model", self.TE_random, self.seTE_random)):
            rows.append((label, est, est - z * se, est + z * se, est / se,
                         2 * stats.norm.sf(abs(est / se))))
        return rows

    def summary(self):
        """Print the results in the layout of ``summary()`` in ``meta``."""
        s, sm = self.studies, self.sm
        width = max(len(str(i)) for i in s.index)
        if self.k > 1:
            extra = f"  {self.subgroup_name}" if self.subgroup_name else ""
            print(f"{'':<{width}} {sm:>8} {'95%-CI':>20} %W(common) %W(random){extra}")
            for name, r in s.iterrows():
                extra = f"  {r[self.subgroup_name]}" if self.subgroup_name else ""
                print(f"{name:<{width}} {r['TE']:>8.4f} [{r['lower']:>8.4f}; {r['upper']:>8.4f}]"
                      f" {r['w.common']:>10.1f} {r['w.random']:>10.1f}{extra}")
            print(f"\nNumber of studies: k = {self.k}")
        n_e, n_c = int(s["n.e"].sum()), int(s["n.c"].sum())
        print(f"Number of observations: o = {n_e + n_c} (o.e = {n_e}, o.c = {n_c})\n")
        if self.k == 1:
            name, r = next(s.iterrows())
            zval = r["TE"] / r["seTE"]
            print(f"{'':<{width}} {sm:>8} {'95%-CI':>20} {'z':>6}  p-value")
            print(f"{name:<{width}} {r['TE']:>8.4f} [{r['lower']:>8.4f}; {r['upper']:>8.4f}]"
                  f" {zval:>6.2f}  {_p(2 * stats.norm.sf(abs(zval)))}")
            return
        print(f"{'':<21}{sm:>8} {'95%-CI':>20} {'z':>6}  p-value")
        for label, est, lo, hi, zval, p in self._pooled_rows():
            print(f"{label:<21}{est:>8.4f} [{lo:>8.4f}; {hi:>8.4f}] {zval:>6.2f}  {_p(p)}")
        h, ci = self.heterogeneity, self.tau2_ci
        print("\nQuantifying heterogeneity (with 95%-CIs):")
        print(f" tau^2 = {self.tau2:.4f} [{ci[0]:.4f}; {ci[1]:.4f}]; "
              f"tau = {np.sqrt(self.tau2):.4f} [{np.sqrt(ci[0]):.4f}; {np.sqrt(ci[1]):.4f}]")
        print(f" I^2 = {100 * h['I2']:.1f}% [{100 * h['I2.lower']:.1f}%; {100 * h['I2.upper']:.1f}%]; "
              f"H = {h['H']:.2f} [{h['H.lower']:.2f}; {h['H.upper']:.2f}]")
        print("\nTest of heterogeneity:")
        print(f"{'Q':>7} d.f.  p-value\n{h['Q']:>7.2f} {h['df']:>4}  {_p(h['pvalue'])}")
        if self.subgroups:
            self._subgroup_summary()
        print("\nDetails of meta-analysis methods:")
        print("- Inverse variance method")
        print("- Restricted maximum-likelihood estimator for tau^2")
        print("- Q-Profile method for confidence interval of tau^2 and tau")
        print("- Calculation of I^2 based on Q")
        if sm == "SMD":
            print("- Hedges' g (bias corrected standardised mean difference; using exact formulae)")

    def _subgroup_summary(self):
        z = stats.norm.ppf(0.975)
        labels = {level: f"{self.subgroup_name} = {level}" for level in self.subgroups}
        width = max(map(len, labels.values()))
        print("\nResults for subgroups (common effect model):")
        print(f"{'':<{width}} {'k':>3} {self.sm:>8} {'95%-CI':>20} {'Q':>6} {'I^2':>6}")
        for level, m in self.subgroups.items():
            est, se = m.TE_common, m.seTE_common
            print(f"{labels[level]:<{width}} {m.k:>3} {est:>8.4f} [{est - z * se:>8.4f}; {est + z * se:>8.4f}]"
                  f" {m.heterogeneity['Q']:>6.2f} {100 * m.heterogeneity['I2']:>5.1f}%")
        within = sum(m.heterogeneity["Q"] for m in self.subgroups.values())
        df_within = sum(m.k - 1 for m in self.subgroups.values())
        between, df_between = self.heterogeneity["Q"] - within, len(self.subgroups) - 1
        print("\nTest for subgroup differences (common effect model):")
        print(f"{'':<15}{'Q':>6} d.f.  p-value")
        print(f"{'Between groups':<15}{between:>6.2f} {df_between:>4}  {_p(stats.chi2.sf(between, df_between))}")
        print(f"{'Within groups':<15}{within:>6.2f} {df_within:>4}  {_p(stats.chi2.sf(within, df_within))}")
        print("\nResults for subgroups (random effects model):")
        print(f"{'':<{width}} {'k':>3} {self.sm:>8} {'95%-CI':>20} {'tau^2':>7} {'tau':>7}")
        for level, m in self.subgroups.items():
            est, se = m.TE_random, m.seTE_random
            print(f"{labels[level]:<{width}} {m.k:>3} {est:>8.4f} [{est - z * se:>8.4f}; {est + z * se:>8.4f}]"
                  f" {m.tau2:>7.4f} {np.sqrt(m.tau2):>7.4f}")
        est = np.array([m.TE_random for m in self.subgroups.values()])
        se = np.array([m.seTE_random for m in self.subgroups.values()])
        between = _q(est, se)
        print("\nTest for subgroup differences (random effects model):")
        print(f"{'':<15}{'Q':>6} d.f.  p-value")
        print(f"{'Between groups':<15}{between:>6.2f} {df_between:>4}  {_p(stats.chi2.sf(between, df_between))}")
        self.subgroup_tests = {"Q.between.common": self.heterogeneity["Q"] - within,
                               "Q.within.common": within, "Q.between.random": between}

    # ---- forest plot
    def forest(self, prediction=False, col_predict="red", filename=None):
        """Forest plot with the study effects and both pooled effects."""
        import matplotlib.pyplot as plt

        s, z = self.studies, stats.norm.ppf(0.975)
        rows = len(s) + 3 + bool(prediction)
        fig, ax = plt.subplots(figsize=(11, 0.33 * rows + 1.2))
        lo = min(s["lower"].min(), self.prediction[0] if prediction else np.inf)
        hi = max(s["upper"].max(), self.prediction[1] if prediction else -np.inf)
        span = hi - lo
        left, right = lo - 0.75 * span, hi + 0.05 * span
        x_ci, x_wc, x_wr = right + 0.42 * span, right + 0.62 * span, right + 0.82 * span
        top = len(s) + 1
        ax.text(left, top, "Study", weight="bold", va="center")
        ax.text(x_ci, top, f"{self.sm}            95%-CI", weight="bold", ha="right", va="center")
        ax.text(x_wc, top, "Weight\n(common)", weight="bold", ha="right", va="center")
        ax.text(x_wr, top, "Weight\n(random)", weight="bold", ha="right", va="center")
        size = 14 * np.sqrt(s["w.common"] / s["w.common"].max()) + 2
        for pos, (name, r), ms in zip(range(len(s), 0, -1), s.iterrows(), size):
            ax.plot([r["lower"], r["upper"]], [pos, pos], color="black", lw=1)
            ax.plot(r["TE"], pos, "s", color="grey", markersize=ms)
            ax.text(left, pos, str(name), va="center")
            ax.text(x_ci, pos, f"{r['TE']:.2f} [{r['lower']:.2f}; {r['upper']:.2f}]", ha="right", va="center")
            ax.text(x_wc, pos, f"{r['w.common']:.1f}%", ha="right", va="center")
            ax.text(x_wr, pos, f"{r['w.random']:.1f}%", ha="right", va="center")
        for pos, (label, est, l, u, *_), w in zip((-0.5, -1.5), self._pooled_rows(), ("w.common", "w.random")):
            ax.fill([l, est, u, est], [pos, pos + 0.3, pos, pos - 0.3], color="grey", edgecolor="black")
            ax.text(left, pos, label, weight="bold", va="center")
            ax.text(x_ci, pos, f"{est:.2f} [{l:.2f}; {u:.2f}]", weight="bold", ha="right", va="center")
            ax.text(x_wc if w == "w.common" else x_wr, pos, "100.0%", weight="bold", ha="right", va="center")
            ax.plot([est, est], [pos, len(s) + 0.5], ls=":" if w == "w.common" else "--", color="grey", lw=1)
        bottom = -2.2
        if prediction:
            ax.plot(self.prediction, [-2.5, -2.5], color=col_predict, lw=5, solid_capstyle="butt")
            ax.text(left, -2.5, "Prediction interval", va="center")
            ax.text(x_ci, -2.5, f"[{self.prediction[0]:.2f}; {self.prediction[1]:.2f}]", ha="right", va="center")
            bottom = -3.2
        h = self.heterogeneity
        ax.text(left, bottom - 0.3, f"Heterogeneity: $I^2$ = {100 * h['I2']:.1f}%, "
                f"$\\tau^2$ = {self.tau2:.4f}, p {'< 0.0001' if h['pvalue'] < 1e-4 else '= %.4f' % h['pvalue']}",
                va="center", fontsize=9)
        ax.axvline(0, color="black", lw=1, ymin=0.08)
        ax.set(xlim=(left, x_wr + 0.02 * span), ylim=(bottom - 0.8, top + 0.8), yticks=[])
        ax.set_xticks([t for t in ax.get_xticks() if lo - 0.02 * span <= t <= hi + 0.02 * span])
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_bounds(lo, hi)
        ax.set_xlabel("Standardised Mean Difference" if self.sm == "SMD" else "Mean Difference", x=(0.5 * (lo + hi) - left) / (x_wr + 0.02 * span - left))
        fig.tight_layout()
        if filename:
            fig.savefig(filename, dpi=150)
        plt.show()


def metacont(n_e, mean_e, sd_e, n_c, mean_c, sd_c, studlab, data,
             sm="MD", subgroup=None, subset=None):
    """Meta-analysis of studies that compare two group means.

    Parameters
    ----------
    n_e, mean_e, sd_e : str
        Columns with sample size, mean and standard deviation of the
        experimental group.
    n_c, mean_c, sd_c : str
        The same for the control group.
    studlab : str
        Column with the study labels.
    data : pandas.DataFrame
    sm : "MD" or "SMD"
        Effect measure: mean difference or standardised mean difference
        (Hedges' g).
    subgroup : str, optional
        Column that defines subgroups of studies.
    subset : list of int, optional
        Row positions (starting at 0) of the studies to analyse.
    """
    if subset is not None:
        data = data.iloc[list(np.atleast_1d(subset))]
    ne, nc = data[n_e].to_numpy(float), data[n_c].to_numpy(float)
    me, mc = data[mean_e].to_numpy(float), data[mean_c].to_numpy(float)
    se_, sc = data[sd_e].to_numpy(float), data[sd_c].to_numpy(float)
    N = ne + nc
    if sm == "MD":
        te = me - mc
        se = np.sqrt(se_ ** 2 / ne + sc ** 2 / nc)
    elif sm == "SMD":
        df = N - 2
        pooled = np.sqrt(((ne - 1) * se_ ** 2 + (nc - 1) * sc ** 2) / df)
        J = np.exp(special.gammaln(df / 2) - np.log(np.sqrt(df / 2)) - special.gammaln((df - 1) / 2))
        K = 1 - (df - 2) / (df * J ** 2)
        te = J * (me - mc) / pooled
        se = np.sqrt(N / (ne * nc) + te ** 2 * K)
    else:
        raise ValueError("sm must be 'MD' or 'SMD'")
    studies = pd.DataFrame({"TE": te, "seTE": se, "n.e": ne, "n.c": nc},
                           index=data[studlab].to_numpy())
    if subgroup is not None:
        studies[subgroup] = data[subgroup].to_numpy()
    return MetaResult(studies, sm, subgroup)
