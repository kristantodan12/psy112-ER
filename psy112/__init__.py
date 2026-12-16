"""Helper functions for the PSY112 Evaluation Research notebooks.

The modules provide, in plain Python, the analyses for which the course
previously called R packages:

* :mod:`psy112.sem_models` – structural equation models with lavaan syntax
  (``sem``, ``cfa``, ``growth``)
* :mod:`psy112.effects` – average and conditional treatment effects
  (``effect_lite``, after EffectLiteR)
* :mod:`psy112.matching` – propensity score matching (``matchit``, after MatchIt)
* :mod:`psy112.meta` – meta-analysis of mean differences (``metacont``, after meta)
"""

from .effects import effect_lite
from .matching import matchit
from .meta import metacont
from .sem_models import cfa, growth, sem

__all__ = ["sem", "cfa", "growth", "effect_lite", "matchit", "metacont"]
