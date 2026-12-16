"""A small structural equation modelling module with lavaan-style syntax.

It covers what the PSY112 notebooks need from the R package ``lavaan``:
maximum likelihood estimation of models with latent variables, mean
structures, fixed parameters, equality constraints (labels), fixed exogenous
covariates and several groups. The defaults follow ``lavaan`` so that the
numbers agree with ``sem()``, ``cfa()`` and ``growth()``.

Supported syntax::

    f =~ x1 + 0.5*x2 + NA*x3 + a*x4   # latent variable, with modifiers
    y ~ x + 1*z                       # regression
    y ~ 1                             # intercept / mean (``y ~ 0*1`` fixes it)
    x1 ~~ x2                          # (residual) variance or covariance

A modifier is a number (fixes the parameter), ``NA`` (frees it) or a label
(parameters with the same label are set equal).
"""

import re

import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = ["sem", "cfa", "growth", "SEMFit"]


# --------------------------------------------------------------------------
# Syntax
# --------------------------------------------------------------------------
def _parse(syntax):
    """Turn model syntax into a list of (lhs, op, rhs, modifier) rows."""
    lines, buffer = [], ""
    for raw in syntax.replace(";", "\n").splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        buffer = f"{buffer} {line}".strip()
        if not buffer.endswith(("+", "~", "=~", "*")):
            lines.append(buffer)
            buffer = ""
    if buffer:
        lines.append(buffer)

    rows = []
    for line in lines:
        match = re.match(r"^(.*?)(=~|~~|~)(.*)$", line)
        if match is None:
            raise ValueError(f"Cannot read model line: '{line}'")
        lhs, op, rhs = (part.strip() for part in match.groups())
        for term in rhs.split("+"):
            term = term.strip()
            mod, name = (None, term)
            if "*" in term:
                mod, name = (part.strip() for part in term.split("*", 1))
            if op == "~" and name == "1":
                rows.append((lhs, "~1", "", mod))
            else:
                rows.append((lhs, op, name, mod))
    return rows


def _modifier(mod):
    """Return (free, value, label) for a modifier string."""
    if mod is None:
        return None
    if mod == "NA":
        return (True, None, None)
    try:
        return (False, float(mod), None)
    except ValueError:
        return (True, None, mod)


class _Spec:
    """Parameter table of one group in RAM notation.

    All variables (observed and latent) are collected in one vector v with
    v = alpha + B v + e and cov(e) = Psi. Loadings and regressions are in B,
    (residual) variances and covariances in Psi, intercepts in alpha.
    """

    def __init__(self, syntax, data_columns, meanstructure, growth, fixed_x):
        rows = _parse(syntax)
        latent = list(dict.fromkeys(r[0] for r in rows if r[1] == "=~"))
        names = []
        for lhs, op, rhs, _ in rows:
            for name in (lhs, rhs):
                if name and name not in names:
                    names.append(name)
        observed = [n for n in names if n not in latent]
        missing = [n for n in observed if n not in data_columns]
        if missing:
            raise KeyError(f"Variables not found in the data: {missing}")

        dependent = {r[0] for r in rows if r[1] == "~"}
        predictors = {r[2] for r in rows if r[1] == "~"}
        indicators = {r[2] for r in rows if r[1] == "=~"}
        # exogenous observed covariates: only ever used as predictors
        exo = [n for n in observed if n in predictors and n not in dependent
               and n not in indicators
               and not any(r[1] in ("~~", "~1") and n in (r[0], r[2]) for r in rows)]
        if not fixed_x:
            exo = []
        observed = [n for n in observed if n not in exo] + exo
        self.observed, self.latent, self.exo = observed, latent, exo
        self.names = observed + latent
        self.meanstructure = meanstructure or growth or any(r[1] == "~1" for r in rows)
        idx = {n: i for i, n in enumerate(self.names)}

        # table: key -> [free, value, label]; key = (matrix, i, j)
        table, order = {}, []

        def put(key, default, mod, lhs, op, rhs):
            entry = _modifier(mod) or default
            if key not in table:
                order.append((key, lhs, op, rhs))
            table[key] = list(entry)

        first_done = set()
        for lhs, op, rhs, mod in rows:
            if op == "=~":
                default = (True, None, None)
                if lhs not in first_done:
                    first_done.add(lhs)
                    default = (False, 1.0, None)
                    parsed = _modifier(mod)
                    if parsed is not None and parsed[2] is not None:
                        mod = None  # a label does not free the marker loading
                put(("B", idx[rhs], idx[lhs]), default, mod, lhs, op, rhs)
            elif op == "~":
                put(("B", idx[lhs], idx[rhs]), (True, None, None), mod, lhs, op, rhs)
            elif op == "~~":
                i, j = sorted((idx[lhs], idx[rhs]))
                put(("P", i, j), (True, None, None), mod, lhs, op, rhs)
            elif op == "~1":
                put(("a", idx[lhs], 0), (True, None, None), mod, lhs, op, rhs)

        # ---- defaults that lavaan adds automatically
        for n in self.names:  # variances
            if n in exo:
                continue
            key = ("P", idx[n], idx[n])
            if key not in table:
                put(key, (True, None, None), None, n, "~~", n)
        lv_x = [n for n in latent if n not in dependent and n not in indicators]
        y = [n for n in self.names if n in dependent and n not in predictors
             and n not in indicators]
        for block in (lv_x, y):  # covariances
            for a in range(len(block)):
                for b in range(a + 1, len(block)):
                    i, j = sorted((idx[block[a]], idx[block[b]]))
                    if ("P", i, j) not in table:
                        put(("P", i, j), (True, None, None), None,
                            block[a], "~~", block[b])
        if self.meanstructure:  # intercepts
            for n in self.names:
                if n in exo:
                    continue
                key = ("a", idx[n], 0)
                if key not in table:
                    is_latent = n in latent
                    free = is_latent if growth else not is_latent
                    put(key, (free, None if free else 0.0, None), None, n, "~1", "")

        self.table, self.order = table, order
        # free parameters (equal labels share one parameter)
        self.free_index, labels = {}, {}
        for key, *_ in order:
            free, _, label = table[key]
            if not free:
                continue
            if label is not None and label in labels:
                self.free_index[key] = labels[label]
            else:
                self.free_index[key] = len(set(self.free_index.values()))
                if label is not None:
                    labels[label] = self.free_index[key]
        self.n_free = len(set(self.free_index.values()))


class _Group:
    """Data, likelihood and derivatives of one group."""

    def __init__(self, spec, data):
        self.spec = spec
        cols = spec.observed
        self.data = data[cols].dropna().astype(float)
        X = self.data.to_numpy()
        self.n = X.shape[0]
        self.m = X.mean(axis=0)
        self.S = np.cov(X, rowvar=False, bias=True).reshape(len(cols), len(cols))
        self.p, self.q = len(cols), len(spec.names)
        self.nx = len(spec.exo)
        self.logdet_S = np.linalg.slogdet(self.S)[1]

    def start(self):
        spec, theta = self.spec, np.zeros(self.spec.n_free)
        sd = np.sqrt(np.diag(self.S))
        for (mat, i, j), k in spec.free_index.items():
            if mat == "B":
                theta[k] = 1.0 if spec.names[j] in spec.latent and i < self.p else 0.0
            elif mat == "P" and i == j:
                theta[k] = 0.5 * self.S[i, i] if i < self.p else 0.05 * np.mean(sd) ** 2
        if spec.meanstructure:  # intercepts/means that reproduce the sample means
            free = sorted({k for (mat, _, _), k in spec.free_index.items() if mat == "a"})
            if free:
                base = self.implied(theta)[1]
                design = np.zeros((self.p, len(free)))
                for c, k in enumerate(free):
                    step = theta.copy()
                    step[k] = 1.0
                    design[:, c] = self.implied(step)[1] - base
                theta[free] = np.linalg.lstsq(design, self.m - base, rcond=None)[0]
        return theta

    def matrices(self, theta):
        spec, q, p = self.spec, self.q, self.p
        B, P, a = np.zeros((q, q)), np.zeros((q, q)), np.zeros(q)
        for key, (free, value, _) in spec.table.items():
            mat, i, j = key
            v = theta[spec.free_index[key]] if free else value
            if mat == "B":
                B[i, j] = v
            elif mat == "P":
                P[i, j] = P[j, i] = v
            else:
                a[i] = v
        if self.nx:  # fixed exogenous covariates: sample moments
            x = slice(p - self.nx, p)
            P[x, x] = self.S[x, x]
            a[x] = self.m[x]
        return B, P, a

    def implied(self, theta):
        B, P, a = self.matrices(theta)
        A = np.linalg.inv(np.eye(self.q) - B)
        full = A @ P @ A.T
        mu = (A @ a)[: self.p] if self.spec.meanstructure else self.m.copy()
        return full[: self.p, : self.p], mu, (A, P, a, full)

    def objective(self, theta):
        """ML discrepancy F and its gradient; chi-square = n * F."""
        sigma, mu, (A, P, a, full) = self.implied(theta)
        sign, logdet = np.linalg.slogdet(sigma)
        if sign <= 0 or not np.isfinite(logdet):
            return 1e10, np.zeros_like(theta)
        inv = np.linalg.inv(sigma)
        d = self.m - mu
        T = self.S + np.outer(d, d)
        F = logdet + np.trace(T @ inv) - self.logdet_S - self.p
        Q = np.zeros((self.q, self.q))
        Q[: self.p, : self.p] = inv - inv @ T @ inv
        qv = np.zeros(self.q)
        qv[: self.p] = -2 * inv @ d
        AtQ = A.T @ Q
        gP = AtQ @ A
        gB = 2 * AtQ @ full
        ga = np.zeros(self.q)
        if self.spec.meanstructure:
            ga = A.T @ qv
            gB = gB + np.outer(ga, A @ a)
        grad = np.zeros_like(theta)
        for (mat, i, j), k in self.spec.free_index.items():
            if mat == "B":
                grad[k] += gB[i, j]
            elif mat == "P":
                grad[k] += gP[i, j] if i == j else 2 * gP[i, j]
            else:
                grad[k] += ga[i]
        return F, grad

    def information(self, theta):
        """Expected information matrix (per observation)."""
        k, h = len(theta), 1e-6
        dS, dm = [], []
        for a in range(k):
            step = np.zeros(k)
            step[a] = h * max(1.0, abs(theta[a]))
            s1, m1, _ = self.implied(theta + step)
            s0, m0, _ = self.implied(theta - step)
            dS.append((s1 - s0) / (2 * step[a]))
            dm.append((m1 - m0) / (2 * step[a]))
        inv = np.linalg.inv(self.implied(theta)[0])
        WS = [inv @ d @ inv for d in dS]
        info = np.zeros((k, k))
        for a in range(k):
            for b in range(a, k):
                info[a, b] = info[b, a] = (0.5 * np.sum(WS[a] * dS[b])
                                           + dm[a] @ inv @ dm[b])
        return info

    def fit(self):
        best = None
        for scale in (1.0, 10.0, 0.1):
            start = self.start()
            for (mat, i, j), k in self.spec.free_index.items():
                if mat == "P" and i == j and i >= self.p:
                    start[k] *= scale
            res = optimize.minimize(self.objective, start, jac=True, method="BFGS",
                                    options={"gtol": 1e-7, "maxiter": 5000})
            if best is None or res.fun < best.fun - 1e-9:
                best = res
            if np.max(np.abs(res.jac)) < 1e-4 and res.fun < 1e9:
                break
        # polish with Fisher scoring steps (matters for variables with large variances)
        theta, F = best.x, best.fun
        for _ in range(10):
            grad = self.objective(theta)[1]
            step = np.linalg.pinv(2 * self.information(theta)) @ grad
            new_F = self.objective(theta - step)[0]
            if not new_F <= F + 1e-12 or np.max(np.abs(step)) < 1e-10:
                break
            theta, F = theta - step, new_F
        best.x, best.fun, best.jac = theta, F, self.objective(theta)[1]
        self.theta = best.x
        self.F = float(best.fun) if best.fun > 1e-9 else 0.0
        self.converged = bool(np.max(np.abs(best.jac)) < 1e-3)
        self.vcov = np.linalg.pinv(self.information(self.theta)) / self.n
        return self

    # ---- quantities derived from the solution
    def n_moments(self):
        p, nx = self.p, self.nx
        total = p * (p + 1) // 2 - nx * (nx + 1) // 2
        if self.spec.meanstructure:
            total += p - nx
        return total

    def loglik(self, F):
        const = self.p * np.log(2 * np.pi) + self.logdet_S + self.p
        if self.nx:  # the fixed covariates do not contribute
            x = slice(self.p - self.nx, self.p)
            const -= (self.nx * np.log(2 * np.pi) + self.nx
                      + np.linalg.slogdet(self.S[x, x])[1])
        return -0.5 * self.n * (const + F)

    def baseline(self):
        """Independence model: only variances (and the covariates' moments)."""
        base = np.diag(np.diag(self.S))
        if self.nx:
            x = slice(self.p - self.nx, self.p)
            base[x, x] = self.S[x, x]
        chisq = self.n * (np.linalg.slogdet(base)[1] - self.logdet_S)
        y = self.p - self.nx
        df = y * (y - 1) // 2 + y * self.nx
        return chisq, df

    def srmr(self):
        sigma, mu, _ = self.implied(self.theta)
        sd = np.sqrt(np.diag(self.S))
        res = (self.S - sigma) / np.outer(sd, sd)
        values = list(res[np.tril_indices(self.p)] ** 2)
        if self.spec.meanstructure:
            values += list(((self.m - mu) / sd) ** 2)
        return np.sqrt(np.mean(values))

    def estimates(self):
        spec, theta = self.spec, self.theta
        se_free = np.sqrt(np.clip(np.diag(self.vcov), 0, None))
        _, _, (A, P, a, full) = self.implied(theta)
        sd_all = np.sqrt(np.clip(np.diag(full), 1e-300, None))
        sd_lv = sd_all.copy()
        sd_lv[: self.p] = 1.0
        idx = {n: i for i, n in enumerate(spec.names)}
        rows = []
        order = list(spec.order)
        for a, n in enumerate(spec.exo):  # show the fixed moments of the covariates
            for other in spec.exo[a:]:
                order.append((("P", idx[n], idx[other]), n, "~~", other))
        for n in spec.exo if spec.meanstructure else []:
            order.append((("a", idx[n], 0), n, "~1", ""))
        B, P, a = self.matrices(theta)
        for key, lhs, op, rhs in order:
            mat, i, j = key
            free, _, label = spec.table.get(key, (False, None, None))
            est = {"B": B, "P": P}[mat][i, j] if mat != "a" else a[i]
            se = se_free[spec.free_index[key]] if free else np.nan
            std = []
            for sd, lv_only in ((sd_lv, True), (sd_all, False)):
                if mat == "B":
                    std.append(est * sd[j] / sd[i])
                elif mat == "a":
                    std.append(est / sd[i])
                elif i == j:
                    std.append(est / sd[i] ** 2)
                else:  # covariances: divide by the (residual) standard deviations
                    r = [np.sqrt(abs(P[k, k])) if (lv_only is False or k >= self.p)
                         else 1.0 for k in (i, j)]
                    std.append(est / (r[0] * r[1]) if r[0] * r[1] > 0 else np.nan)
            z = est / se if free and se > 0 else np.nan
            rows.append({"lhs": lhs, "op": op, "rhs": rhs, "label": label or "",
                         "est": est, "se": se, "z": z,
                         "pvalue": 2 * stats.norm.sf(abs(z)),
                         "std.lv": std[0], "std.all": std[1]})
        return pd.DataFrame(rows)

    def factor_scores(self, data):
        """Regression factor scores for the latent variables."""
        sigma, mu, (A, P, a, full) = self.implied(self.theta)
        weights = full[self.p:, : self.p] @ np.linalg.inv(sigma)
        mean_lv = (A @ a)[self.p:] if self.spec.meanstructure else np.zeros(self.q - self.p)
        X = data[self.spec.observed].to_numpy(dtype=float)
        scores = mean_lv + (X - mu) @ weights.T
        return pd.DataFrame(scores, index=data.index, columns=self.spec.latent)


# --------------------------------------------------------------------------
# Result object
# --------------------------------------------------------------------------
def _rmsea_ci(chisq, df, n, groups, level=0.90):
    if df <= 0:
        return 0.0, 0.0

    def bound(prob):
        if stats.chi2.cdf(chisq, df) < prob:
            return 0.0
        f = lambda ncp: stats.ncx2.cdf(chisq, df, ncp) - prob
        return optimize.brentq(f, 1e-10, max(chisq * 4, 100))

    lower = bound(1 - (1 - level) / 2)
    upper = bound((1 - level) / 2)
    return tuple(np.sqrt(ncp / (n * df)) * np.sqrt(groups) for ncp in (lower, upper))


class SEMFit:
    """A fitted model. Use ``summary()``, ``estimates``, ``fit_measures()``."""

    def __init__(self, groups, labels, group_name):
        self.groups, self.group_labels, self.group_name = groups, labels, group_name
        spec = groups[0].spec
        self.observed, self.latent = spec.observed, spec.latent
        self.converged = all(g.converged for g in groups)
        self.nobs = sum(g.n for g in groups)
        self.npar = sum(g.spec.n_free for g in groups)
        tables = []
        for label, g in zip(labels, groups):
            table = g.estimates()
            if group_name is not None:
                table.insert(3, "group", label)
            tables.append(table)
        self.estimates = pd.concat(tables, ignore_index=True)

    def fit_measures(self):
        """Fit indices as a pandas Series (same definitions as lavaan)."""
        gs, n, G = self.groups, self.nobs, len(self.groups)
        chisq = sum(g.n * g.F for g in gs)
        df = sum(g.n_moments() - g.spec.n_free for g in gs)
        base = [g.baseline() for g in gs]
        b_chisq, b_df = sum(b[0] for b in base), sum(b[1] for b in base)
        logl = sum(g.loglik(g.F) for g in gs)
        d_model, d_base = max(chisq - df, 0), max(b_chisq - b_df, chisq - df, 0)
        cfi = 1 - d_model / d_base if d_base > 0 else 1.0
        tli = 1.0
        if df > 0 and b_df > 0:
            tli = ((b_chisq / b_df) - (chisq / df)) / ((b_chisq / b_df) - 1)
        rmsea = np.sqrt(max(chisq / (n * df) - 1 / n, 0)) * np.sqrt(G) if df > 0 else 0.0
        lower, upper = _rmsea_ci(chisq, df, n, G)
        return pd.Series({
            "npar": self.npar, "nobs": n,
            "chisq": chisq, "df": df,
            "pvalue": stats.chi2.sf(chisq, df) if df > 0 else np.nan,
            "baseline.chisq": b_chisq, "baseline.df": b_df,
            "baseline.pvalue": stats.chi2.sf(b_chisq, b_df) if b_df > 0 else np.nan,
            "cfi": cfi, "tli": tli,
            "logl": logl, "unrestricted.logl": sum(g.loglik(0.0) for g in gs),
            "aic": -2 * logl + 2 * self.npar,
            "bic": -2 * logl + np.log(n) * self.npar,
            "rmsea": rmsea, "rmsea.ci.lower": lower, "rmsea.ci.upper": upper,
            "srmr": sum(g.n * g.srmr() for g in gs) / n,
        })

    def predict(self, data):
        """Factor scores (regression method) for the rows of ``data``."""
        if len(self.groups) > 1:
            raise NotImplementedError("Factor scores are available for one group.")
        return self.groups[0].factor_scores(data)

    def summary(self, fit_measures=True, standardized=True):
        """Print the results in the layout of lavaan's ``summary()``."""
        print(self._summary(fit_measures, standardized))

    # ---- text output
    def _summary(self, fit_measures, standardized):
        fm = self.fit_measures()
        out = []

        def line(text, value="", fmt="{:.3f}"):
            if not isinstance(value, str):
                value = fmt.format(value)
            out.append(f"  {text:<45}{value:>10}")

        status = "ended normally" if self.converged else "did NOT converge"
        out.append(f"psy112 sem (maximum likelihood) {status}\n")
        line("Estimator", "ML")
        line("Number of model parameters", fm["npar"], "{:.0f}")
        out.append("")
        if len(self.groups) == 1:
            line("Number of observations", self.nobs, "{:.0f}")
        else:
            out.append("  Number of observations per group:")
            for label, g in zip(self.group_labels, self.groups):
                line(f"  {label}", g.n, "{:.0f}")
        out.append("\nModel Test User Model:\n")
        line("Test statistic", fm["chisq"])
        line("Degrees of freedom", fm["df"], "{:.0f}")
        if fm["df"] > 0:
            line("P-value (Chi-square)", fm["pvalue"])
        if len(self.groups) > 1:
            out.append("  Test statistic for each group:")
            for label, g in zip(self.group_labels, self.groups):
                line(f"  {label}", g.n * g.F)
        if fit_measures:
            out.append("\nModel Test Baseline Model:\n")
            line("Test statistic", fm["baseline.chisq"])
            line("Degrees of freedom", fm["baseline.df"], "{:.0f}")
            line("P-value", fm["baseline.pvalue"])
            out.append("\nUser Model versus Baseline Model:\n")
            line("Comparative Fit Index (CFI)", fm["cfi"])
            line("Tucker-Lewis Index (TLI)", fm["tli"])
            out.append("\nLoglikelihood and Information Criteria:\n")
            line("Loglikelihood user model (H0)", fm["logl"])
            line("Loglikelihood unrestricted model (H1)", fm["unrestricted.logl"])
            out.append("")
            line("Akaike (AIC)", fm["aic"])
            line("Bayesian (BIC)", fm["bic"])
            out.append("\nRoot Mean Square Error of Approximation:\n")
            line("RMSEA", fm["rmsea"])
            line("90 Percent confidence interval - lower", fm["rmsea.ci.lower"])
            line("90 Percent confidence interval - upper", fm["rmsea.ci.upper"])
            out.append("\nStandardized Root Mean Square Residual:\n")
            line("SRMR", fm["srmr"])
        out.append("\nParameter Estimates:\n")
        line("Standard errors", "Standard")
        line("Information", "Expected")
        for number, (label, g) in enumerate(zip(self.group_labels, self.groups), 1):
            table = self.estimates
            if self.group_name is not None:
                out.append(f"\n\nGroup {number} [{label}]:")
                table = table[table["group"] == label]
            out.extend(self._parameter_block(table, g.spec, standardized))
        return "\n".join(out)

    def _parameter_block(self, table, spec, standardized):
        header = f"{'':<19}{'Estimate':>8}{'Std.Err':>9}{'z-value':>9}{'P(>|z|)':>9}"
        if standardized:
            header += f"{'Std.lv':>9}{'Std.all':>9}"
        dependent = {r["lhs"] for _, r in table.iterrows() if r["op"] == "~"}
        dependent |= {r["rhs"] for _, r in table.iterrows() if r["op"] == "=~"}

        def name(n):  # lavaan marks residual (co)variances and intercepts with a dot
            return f".{n}" if n in dependent else n

        def row(label, r, indent=4):
            label = " " * indent + label
            if r["label"]:
                label = f"{label[:13]:<13}{'(' + r['label'][:4] + ')':>6}"
            text = f"{label[:19]:<19}{r['est']:>8.3f}"
            if np.isnan(r["se"]):
                text += " " * 27
            else:
                text += f"{r['se']:>9.3f}{r['z']:>9.3f}{r['pvalue']:>9.3f}"
            if standardized:
                text += f"{r['std.lv']:>9.3f}{r['std.all']:>9.3f}"
            return text

        out = []
        sections = [("=~", "Latent Variables"), ("~", "Regressions"),
                    ("cov", "Covariances"), ("~1", "Intercepts"), ("var", "Variances")]
        for op, title in sections:
            if op == "cov":
                part = table[(table["op"] == "~~") & (table["lhs"] != table["rhs"])]
            elif op == "var":
                part = table[(table["op"] == "~~") & (table["lhs"] == table["rhs"])]
            else:
                part = table[table["op"] == op]
            if part.empty:
                continue
            out += ["", f"{title}:", header]
            if op in ("=~", "~", "cov"):
                for lhs, block in part.groupby("lhs", sort=False):
                    shown = name(lhs) if op == "cov" else lhs
                    out.append(f"  {shown} {'~~' if op == 'cov' else op}")
                    for _, r in block.iterrows():
                        out.append(row(name(r["rhs"]) if op == "cov" else r["rhs"], r))
            else:
                for _, r in part.iterrows():
                    out.append(row(name(r["lhs"]), r, indent=3 if name(r["lhs"])[0] == "." else 4))
        return out

    def plot(self, filename=None):
        """Draw a path diagram: latent variables as circles, observed
        variables as squares, loadings and regressions as arrows and
        covariances as dashed curves."""
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

        spec = self.groups[0].spec
        table = self.estimates
        if self.group_name is not None:
            table = table[table["group"] == self.group_labels[0]]
        indicators = list(dict.fromkeys(table.loc[table["op"] == "=~", "rhs"]))
        bottom = [n for n in spec.observed if n in indicators]
        middle = [n for n in spec.latent if n not in indicators]
        between = [n for n in spec.latent if n in indicators]
        top = [n for n in spec.observed if n not in indicators]
        rows = [r for r in (bottom, between, middle, top) if r]
        width = max(len(r) for r in rows)
        pos = {}
        for level, row in enumerate(rows):
            for k, n in enumerate(row):
                pos[n] = ((k + 0.5) * width / len(row), 2.2 * level)
        fig, ax = plt.subplots(figsize=(max(6, 1.3 * width), 1.9 * len(rows) + 1.5))
        radius = 0.33
        for n, (x, y) in pos.items():
            if n in spec.latent:
                ax.add_patch(Circle((x, y), radius, fill=False, lw=1.5))
            else:
                ax.add_patch(Rectangle((x - radius, y - radius), 2 * radius, 2 * radius,
                                       fill=False, lw=1.5))
            ax.text(x, y, n, ha="center", va="center", fontsize=8 if len(n) <= 6 else 6)

        def arrow(a, b, style, curved=0.0, **kw):
            (x0, y0), (x1, y1) = pos[a], pos[b]
            length = np.hypot(x1 - x0, y1 - y0)
            shrink = radius / length if length else 0
            start = (x0 + (x1 - x0) * shrink, y0 + (y1 - y0) * shrink)
            end = (x1 - (x1 - x0) * shrink, y1 - (y1 - y0) * shrink)
            ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=10,
                                         connectionstyle=f"arc3,rad={curved}", **kw))

        for _, r in table.iterrows():
            fixed = np.isnan(r["se"])
            if r["op"] == "=~":
                arrow(r["lhs"], r["rhs"], "-|>", ls="--" if fixed else "-", color="black")
            elif r["op"] == "~":
                arrow(r["rhs"], r["lhs"], "-|>", ls="--" if fixed else "-", color="black")
            elif r["op"] == "~~" and r["lhs"] != r["rhs"] and r["est"] != 0:
                arrow(r["lhs"], r["rhs"], "<|-|>", curved=0.35, ls=":", color="grey")
        ax.set(xlim=(-0.2, width + 0.2), ylim=(-0.8, 2.2 * (len(rows) - 1) + 0.9))
        ax.set_aspect("equal")
        ax.axis("off")
        if filename:
            fig.savefig(filename, dpi=150, bbox_inches="tight")
        plt.show()

    def __repr__(self):
        fm = self.fit_measures()
        return (f"<SEMFit: {self.npar} parameters, n = {self.nobs}, "
                f"chi-square = {fm['chisq']:.3f}, df = {fm['df']:.0f}>")


# --------------------------------------------------------------------------
# User functions
# --------------------------------------------------------------------------
def sem(model, data, meanstructure=False, group=None, fixed_x=True, _growth=False):
    """Fit a structural equation model by maximum likelihood.

    Parameters
    ----------
    model : str
        Model in lavaan syntax (see the module description).
    data : pandas.DataFrame
        Raw data. Rows with missing values in the model variables are dropped.
    meanstructure : bool
        Estimate intercepts and means. Switched on automatically when the
        model contains a ``~ 1`` term.
    group : str, optional
        Column that defines groups. All parameters are estimated per group.
    fixed_x : bool
        Treat observed covariates as fixed (their means, variances and
        covariances are set to the sample values), as lavaan does.
    """
    if group is None:
        frames, labels = [data], [None]
    else:
        data = data[data[group].notna()]
        values = list(dict.fromkeys(data[group]))
        frames = [data[data[group] == value] for value in values]
        labels = [int(v) if isinstance(v, float) and v.is_integer() else v for v in values]
    groups = []
    for frame in frames:
        spec = _Spec(model, frame.columns, meanstructure, _growth, fixed_x)
        groups.append(_Group(spec, frame).fit())
    return SEMFit(groups, labels, group)


def cfa(model, data, meanstructure=False, group=None):
    """Confirmatory factor analysis (same as :func:`sem`)."""
    return sem(model, data, meanstructure=meanstructure, group=group)


def growth(model, data, group=None):
    """Growth curve model: intercepts of the observed variables are fixed to
    zero and the means of the latent growth factors are estimated."""
    return sem(model, data, meanstructure=True, group=group, _growth=True)
