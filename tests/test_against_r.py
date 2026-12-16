"""Compare the psy112 helper functions with results from R.

The reference values in ``r_reference.json`` come from lavaan and MatchIt
(see ``r_reference.R``). The EffectLiteR and meta values are the outputs that
were stored in the course notebooks when these still called R.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import psy112.sem_models as sem_models
from psy112 import cfa, effect_lite, matchit, metacont

DATA = Path(__file__).resolve().parents[1] / "book" / "Seminar"
REF = json.loads((Path(__file__).parent / "r_reference.json").read_text())


def load(name):
    if name == "bull_data":
        fp = pd.read_csv(DATA / "LSCM_and_GCM/Datasets/fairplayer.csv")
        both = pd.concat([fp[(fp.IGL == 0) & (fp.IGS == 0)], fp[fp.IGL == 1]])
        return both.drop(columns=["IGS"]).rename(columns={"IGL": "group"})
    return pd.read_csv(DATA / name)


@pytest.mark.parametrize("name", list(REF["lavaan"]))
def test_sem_matches_lavaan(name):
    ref = REF["lavaan"][name]
    fit = getattr(sem_models, ref["function"])(ref["model"], load(ref["data"]), **ref["kwargs"])
    assert fit.converged
    measures = fit.fit_measures()
    for key, value in ref["fit"].items():
        assert measures[key] == pytest.approx(value, abs=2e-3), key

    est = fit.estimates.copy()
    if "group" in est:
        est["group"] = est["group"].map({g: i + 1 for i, g in enumerate(fit.group_labels)})
    else:
        est["group"] = 1

    def key(lhs, op, rhs, group):
        pair = tuple(sorted((lhs, rhs))) if op == "~~" else (lhs, rhs)
        return (op, pair, group)

    mine = {key(r["lhs"], r["op"], r["rhs"], r["group"]): r for r in est.to_dict("records")}
    for lhs, op, rhs, group, value, se, std_all in ref["estimates"]:
        row = mine[key(lhs, op, rhs, group)]
        assert row["est"] == pytest.approx(value, abs=1e-3, rel=1e-4)
        assert row["se"] == pytest.approx(se, abs=1e-3, rel=1e-4)
        assert row["std.all"] == pytest.approx(std_all, abs=1e-3)


def scores():
    data = load("EffectLiteR/Datasets/sophonet_data_simulated.csv")
    fit = cfa(REF["lavaan"]["cfa"]["model"], data)
    return data, fit.predict(data)


def test_factor_scores_match_lavpredict():
    _, predicted = scores()
    for name, values in REF["lavPredict_first_rows"].items():
        assert predicted[name].to_numpy()[:5] == pytest.approx(values, abs=1e-4)


def test_effect_lite_matches_effectliter():
    data, predicted = scores()
    res = effect_lite(pd.concat([data, predicted], axis=1), y="eta", x="tb",
                      z=["comorbid", "iip.lov", "iip.dom", "xi1", "xi2", "xi3", "xi4", "xi5"])
    g0, g1 = res.g[0], res.g[1]
    assert g0.loc["g000", ["Estimate", "SE"]].tolist() == pytest.approx([-0.156, 0.060], abs=6e-4)
    assert g0.loc["g004", ["Estimate", "SE"]].tolist() == pytest.approx([0.497, 0.072], abs=6e-4)
    assert g1.loc["g102", ["Estimate", "SE"]].tolist() == pytest.approx([0.315, 0.105], abs=6e-4)
    assert g1.loc["g108", ["Estimate", "SE"]].tolist() == pytest.approx([-0.739, 0.450], abs=6e-4)
    assert res.hypotheses["Wald Chi-Square"].tolist() == pytest.approx([15.5, 150.8, 22.0, 43.9], abs=0.06)
    assert res.adjusted_means["Estimate"].tolist() == pytest.approx([-0.0769, 0.0799], abs=6e-5)
    assert res.adjusted_means["SE"].tolist() == pytest.approx([0.0321, 0.0360], abs=6e-5)
    avg = res.average_effects.iloc[0]
    assert [avg["Estimate"], avg["SE"], avg["Effect Size"]] == pytest.approx([0.157, 0.0398, 0.338], abs=6e-4)
    given = res.effects_given_treatment
    assert given["Estimate"].tolist() == pytest.approx([0.154, 0.160], abs=6e-4)
    assert given["Effect Size"].tolist() == pytest.approx([0.333, 0.345], abs=6e-4)


@pytest.mark.parametrize("ratio", [1, 2])
def test_matchit_matches_matchit(ratio):
    data = pd.read_csv(DATA / "PSM/Datasets/au_data.csv")
    before, after, sizes = matchit("group ~ age + b_sex + f_inte", data, ratio=ratio).balance()
    for table, ref in ((before, REF["matchit"][str(ratio)]["all"]),
                       (after, REF["matchit"][str(ratio)]["matched"])):
        for variable, row in ref.items():
            for column, value in row.items():
                if value is not None:
                    assert table.loc[variable, column] == pytest.approx(value, abs=1e-5)
    assert sizes.loc["Matched"].tolist() == [28 * ratio, 28]


def meta_data():
    data = pd.read_csv(DATA / "Meta_Analysis/Datasets/dataset02.csv")
    data.columns = ["author", "n_e", "mean_e", "sd_e", "n_c", "mean_c", "sd_c"]
    data["duration"] = ["> 2 weeks"] * 8 + ["< 2 weeks"] * 9
    return data


def test_metacont_mean_difference_matches_meta():
    m = metacont("n_e", "mean_e", "sd_e", "n_c", "mean_c", "sd_c", "author", meta_data())
    assert [m.TE_common, m.TE_random] == pytest.approx([-1.1761, -3.6227], abs=6e-5)
    assert m.tau2 == pytest.approx(7.8569, abs=2e-4)
    assert list(m.tau2_ci) == pytest.approx([4.7405, 96.9613], abs=6e-4)
    assert m.heterogeneity["Q"] == pytest.approx(132.02, abs=6e-3)
    assert m.heterogeneity["I2"] == pytest.approx(0.879, abs=6e-4)


def test_metacont_smd_and_subgroups_match_meta():
    m = metacont("n_e", "mean_e", "sd_e", "n_c", "mean_c", "sd_c", "author", meta_data(),
                 sm="SMD", subgroup="duration")
    first = m.studies.iloc[0]
    assert [first["TE"], first["lower"], first["upper"]] == pytest.approx([-0.5990, -1.3299, 0.1319], abs=6e-5)
    assert [m.TE_common, m.TE_random] == pytest.approx([-0.3918, -0.6056], abs=6e-5)
    assert [m.seTE_common ** 2, m.seTE_random ** 2] == pytest.approx([0.0049, 0.0278], abs=6e-5)
    assert m.tau2 == pytest.approx(0.3415, abs=6e-5)
    assert list(m.prediction) == pytest.approx([-1.89, 0.68], abs=6e-3)
    long, short = m.subgroups["> 2 weeks"], m.subgroups["< 2 weeks"]
    assert [long.TE_common, short.TE_common] == pytest.approx([-0.5208, -0.3086], abs=6e-5)
    assert [long.TE_random, short.TE_random] == pytest.approx([-0.5781, -0.6066], abs=6e-5)
    assert [long.tau2, short.tau2] == pytest.approx([0.0284, 0.8058], abs=6e-5)
