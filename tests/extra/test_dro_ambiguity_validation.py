"""Coverage for DRO ambiguity-set validation paths."""

import pytest

from rsome import dro


def test_scenario_index_requires_an_integer_or_iterable_of_integers():
    model = dro.Model(2)
    x = model.dvar()

    with pytest.raises(TypeError, match="Unknown type for scenario indexes."):
        model.st(x == 0, s=1.5)


def test_ambiguity_set_rejects_repeated_probability_definition():
    model = dro.Model(2)
    ambiguity_set = model.ambiguity()
    probability = model.p
    ambiguity_set.probset(probability.sum() == 1)

    with pytest.raises(RuntimeError, match="Repeated definition"):
        ambiguity_set.probset(probability >= 0)


def test_ambiguity_set_reports_undefined_scenario_supports():
    model = dro.Model(3)
    ambiguity_set = model.ambiguity()

    with pytest.raises(RuntimeError, match="undefined support"):
        ambiguity_set.supports_defined()
