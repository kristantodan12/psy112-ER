"""Average and conditional treatment effects, following the R package
``EffectLiteR`` (Mayer, Dietzfelbinger, Rosseel & Steyer, 2016).

``effect_lite()`` covers the case used in the course: one outcome, one
treatment variable and continuous covariates, all of them observed (latent
variables enter as factor scores). The outcome is regressed on the covariates
separately in every treatment group,

    E(Y | X, Z) = g0(Z) + g1(Z) * I(X=1) + ...

and the average effect is the expectation of the effect function g1(Z) over
the distribution of the covariates. Covariate means and group sizes are
treated as random, and standard errors are robust (sandwich), which
corresponds to ``effectLite(..., estimator = "mlr", homoscedasticity = FALSE)``.
"""

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["effect_lite", "EffectLiteResult"]


def _table(est, infl, names):
    """Estimates with standard errors from influence functions."""
    n = infl.shape[0]
    se = np.sqrt(np.sum(infl ** 2, axis=0)) / n
    z = est / se
    return pd.DataFrame({"Estimate": est, "SE": se, "Est./SE": z,
                         "p-value": 2 * stats.norm.sf(np.abs(z))}, index=names)


def _wald(est, infl):
    n = infl.shape[0]
    cov = infl.T @ infl / n ** 2
    chisq = float(est @ np.linalg.solve(cov, est))
    return chisq, len(est), stats.chi2.sf(chisq, len(est))


class EffectLiteResult:
    """Result of :func:`effect_lite`. The tables are pandas DataFrames:
    ``g`` (dict of regression coefficient tables), ``hypotheses``,
    ``adjusted_means``, ``average_effects``, ``effects_given_treatment`` and
    ``conditional_effects`` (one row per person)."""

    def summary(self):
        z_names = ", ".join(f"Z{k + 1}={name}" for k, name in enumerate(self.z))
        fmt = {"display.float_format": "{:.3f}".format, "display.width": 200}
        print("--------------------- Variables ---------------------\n")
        print(f"Outcome variable Y:  {self.y}")
        print(f"Treatment variable X:  {self.x}   (Reference group:  {self.levels[0]})")
        print(f"Continuous covariates in Z: {z_names}\n")
        print("Cell counts:")
        print(self.counts.to_string(), "\n")
        print("--------------------- Regression Model ---------------------\n")
        terms = " + ".join(f"g{{g}}0{k} * Z{k}" for k in range(1, len(self.z) + 1))
        effects = " + ".join(f"g{g}(Z)*I_X={g}" for g in range(1, len(self.levels)))
        print(f" E(Y|X,Z) = g0(Z) + {effects}")
        for g in range(len(self.levels)):
            print(f"  g{g}(Z) = g{g}00 + " + terms.replace("{g}", str(g)))
        with pd.option_context(*[v for item in fmt.items() for v in item]):
            for g, level in enumerate(self.levels):
                title = (f"Intercept Function g0(Z)  [Reference group: {level}]" if g == 0
                         else f"Effect Function g{g}(Z)   [{self.x}: {level} vs. {self.levels[0]}]")
                print(f"\n {title}\n")
                print(self.g[g].to_string())
            print("\n--------------------- Main Hypotheses ---------------------\n")
            print(self.hypotheses.to_string(formatters={"p-value": "{:.2e}".format,
                                                         "Wald Chi-Square": "{:.1f}".format}))
            print("\n--------------------- Adjusted Means ---------------------\n")
            print(self.adjusted_means.to_string(float_format="{:.4f}".format))
            for title, table in (("Average Effects", self.average_effects),
                                 ("Effects given a Treatment Condition",
                                  self.effects_given_treatment)):
                print(f"\n--------------------- {title} ---------------------\n")
                print(table.to_string(formatters={"p-value": "{:.2e}".format,
                                                  "SE": "{:.4f}".format}))


def effect_lite(data, y, x, z, control=None):
    """Estimate average and conditional effects of a treatment.

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
        Outcome variable.
    x : str
        Treatment variable (two or more groups).
    z : list of str
        Continuous covariates.
    control : optional
        Level of ``x`` used as reference group (default: the first level in
        sorted order).
    """
    z = list(z)
    data = data[[y, x] + z].dropna()
    levels = sorted(data[x].unique())
    if control is not None:
        levels = [control] + [level for level in levels if level != control]
    N, K = len(data), len(z) + 1
    Z = np.column_stack([np.ones(N), data[z].to_numpy(dtype=float)])
    Y = data[y].to_numpy(dtype=float)
    X = data[x].to_numpy()
    Ez = Z.mean(axis=0)
    infl_Ez = Z - Ez

    beta, infl_beta, Ez_group, infl_Ez_group = [], [], [], []
    for level in levels:
        in_group = X == level
        n_g = in_group.sum()
        Zg, Yg = Z[in_group], Y[in_group]
        b = np.linalg.lstsq(Zg, Yg, rcond=None)[0]
        influence = np.zeros((N, K))
        influence[in_group] = (Zg * (Yg - Zg @ b)[:, None]) @ np.linalg.inv(Zg.T @ Zg / n_g) * N / n_g
        beta.append(b)
        infl_beta.append(influence)
        Ez_group.append(Zg.mean(axis=0))
        centred = np.zeros((N, K))
        centred[in_group] = (Zg - Zg.mean(axis=0)) * N / n_g
        infl_Ez_group.append(centred)

    res = EffectLiteResult()
    res.y, res.x, res.z, res.levels = y, x, z, levels
    res.counts = data[x].value_counts().reindex(levels).rename("n").to_frame().T

    # regression coefficients: g0 = control group, g_t = difference to control
    g = [beta[0]] + [b - beta[0] for b in beta[1:]]
    infl_g = [infl_beta[0]] + [i - infl_beta[0] for i in infl_beta[1:]]
    res.g = {t: _table(g[t], infl_g[t], [f"g{t}0{k}" for k in range(K)])
             for t in range(len(levels))}

    # adjusted means and effects (delta method via influence functions)
    def expectation(coef, infl_coef, mean, infl_mean):
        return coef @ mean, infl_coef @ mean + infl_mean @ coef

    adj = [expectation(beta[t], infl_beta[t], Ez, infl_Ez) for t in range(len(levels))]
    res.adjusted_means = _table(np.array([a[0] for a in adj]),
                                np.column_stack([a[1] for a in adj]),
                                [f"Adj.Mean{t}" for t in range(len(levels))]).drop(columns="p-value")

    sd_control = np.std(Y[X == levels[0]])
    average, given = [], []
    for t in range(1, len(levels)):
        average.append((f"E[g{t}(Z)]",) + expectation(g[t], infl_g[t], Ez, infl_Ez))
        for c in range(len(levels)):
            given.append((f"E[g{t}(Z)|X={c}]",)
                         + expectation(g[t], infl_g[t], Ez_group[c], infl_Ez_group[c]))
    for name, rows in (("average_effects", average), ("effects_given_treatment", given)):
        table = _table(np.array([r[1] for r in rows]), np.column_stack([r[2] for r in rows]),
                       [r[0] for r in rows])
        table["Effect Size"] = table["Estimate"] / sd_control
        setattr(res, name, table)

    # main hypotheses (Wald tests)
    tests = {
        "No average effects": _wald(np.array([r[1] for r in average]),
                                    np.column_stack([r[2] for r in average])),
        "No covariate effects in control group": _wald(g[0][1:], infl_g[0][:, 1:]),
        "No treatment*covariate interaction": _wald(
            np.concatenate([gt[1:] for gt in g[1:]]), np.hstack([i[:, 1:] for i in infl_g[1:]])),
        "No treatment effects": _wald(np.concatenate(g[1:]), np.hstack(infl_g[1:])),
    }
    res.hypotheses = pd.DataFrame(tests, index=["Wald Chi-Square", "df", "p-value"]).T
    res.hypotheses["df"] = res.hypotheses["df"].astype(int)

    # conditional effects: value of the effect function for every person
    cond = data.copy()
    for t in range(1, len(levels)):
        cond[f"g{t}"] = Z @ g[t]
        cond[f"se_g{t}"] = np.sqrt(np.einsum("ij,jk,ik->i", Z, infl_g[t].T @ infl_g[t] / N ** 2, Z))
    res.conditional_effects = cond
    return res
