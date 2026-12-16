<div style="padding-top:1em; padding-bottom: 0.5em;">
<img src="logo.png" width =150 align="right" />
</div>

# Evaluation Research

## Online usage (recommended)

Course materials for the psy112-Evaluation Research seminar of the Neurocognitive Psychology Master's course at the University of Oldenburg. The content should primarily be accessed from the online book: [![Jupyter Book Badge](https://raw.githubusercontent.com/jupyter-book/jupyter-book/next/docs/media/images/badge.svg)](https://kristantodan12.github.io/psy112-ER/)


## Local usage

Running the book locally requires to first build the book from source:

```python
cd <path/to/book/>
pip install -r requirements.txt
jb build .
```

This will create the html files in the `_build/` folder. The book can then be used by opening the `_build/html/index.html` file in a browser.

## Running the notebooks

All analyses run in Python; R is not required. Analyses for which the course used to call R packages (`lavaan`, `EffectLiteR`, `MatchIt`, `meta`) are provided by the small helper package `psy112` in this repository. `pip install -r requirements.txt` installs it together with the other dependencies. To add it to an existing environment without cloning the repository, run:

```
pip install git+https://github.com/kristantodan12/psy112-ER
```

| Function | Purpose | R counterpart |
| --- | --- | --- |
| `sem()`, `cfa()`, `growth()` | Structural equation models written in lavaan syntax | `lavaan` |
| `effect_lite()` | Average and conditional treatment effects | `EffectLiteR` |
| `matchit()` | Propensity score matching | `MatchIt` |
| `metacont()` | Meta-analysis of (standardised) mean differences | `meta` |

Multi-level models use `statsmodels` (`mixedlm`). The helper functions are tested against results from R: `pip install pytest` and run `pytest tests`.
