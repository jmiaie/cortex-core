"""Match strength in the deployment config: `[gate] match_strength` and a
brain's `match_strength`."""
import textwrap

import pytest

from cortex.config import ConfigError, load, summarize

DEMO = '''
[brains.locus]
kind = "demo-locus"
[brains.kg]
kind = "demo-kg"
'''


def cfg(tmp_path, text=""):
    path = tmp_path / "cortex.toml"
    path.write_text(DEMO + textwrap.dedent(text))
    return path


def test_the_gate_uses_match_strength_unless_told_not_to(tmp_path):
    d = load(cfg(tmp_path))
    try:
        assert d.router.gate.config.use_match_strength is True
    finally:
        d.close()
    d = load(cfg(tmp_path, "[gate]\nmatch_strength = false\n"))
    try:
        assert d.router.gate.config.use_match_strength is False
    finally:
        d.close()


def test_a_tenant_can_switch_it_off_for_itself_and_inherits_the_rest(tmp_path):
    d = load(cfg(tmp_path, '''
        [gate]
        tau_low = 0.5
        [tenants.acme.gate]
        match_strength = false
    '''))
    try:
        assert d.router.gate.config.use_match_strength is True
        tenant = d.router._tenants["acme"].gate
        assert tenant.use_match_strength is False and tenant.tau_low == 0.5
    finally:
        d.close()


def test_a_wrong_type_names_the_key(tmp_path):
    with pytest.raises(ConfigError, match=r"\[gate\] match_strength: must be true or false"):
        load(cfg(tmp_path, '[gate]\nmatch_strength = "yes"\n'))


def test_a_brain_can_declare_that_its_hits_are_measured_or_not(tmp_path):
    d = load(cfg(tmp_path, '''
        [brains.mine]
        kind = "demo-ompa"
        match_strength = "lexical"
        [brains.locus.competence]
        factual = 0.9
    '''))
    try:
        assert d.router.brains["mine"].match_strength == "lexical"
        assert d.router.brains["locus"].match_strength == ""
    finally:
        d.close()


BRAIN = """
from cortex.adapters.base import Brain, Result

class Mine(Brain):
    match_strength = "lexical"          # what the class declares
    def search(self, query, limit=5):
        return [Result(id="a", text="alpha beta", score=1.0, origin="docs/a")]
"""


def test_none_switches_off_what_a_brain_class_declares_and_lexical_switches_it_on(tmp_path):
    (tmp_path / "mybrain.py").write_text(BRAIN)
    base = '[brains.eng]\nkind = "python"\nclass = "mybrain:Mine"\n'
    for extra, expected in (("", "lexical"), ('match_strength = "none"\n', ""),
                            ('match_strength = "lexical"\n', "lexical")):
        path = tmp_path / "c.toml"
        path.write_text(base + extra)
        d = load(path)
        try:
            assert d.router.brains["eng"].match_strength == expected, extra
        finally:
            d.close()


def test_a_value_that_is_not_one_of_the_two_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="match_strength: must be one of lexical, none"):
        load(cfg(tmp_path, '[brains.x]\nkind = "demo-kg"\nmatch_strength = "semantic"\n'))


def test_check_says_which_brains_are_measured_and_whether_the_gate_uses_it(tmp_path):
    d = load(cfg(tmp_path, '[brains.mine]\nkind = "demo-ompa"\nmatch_strength = "lexical"\n'))
    try:
        text = "\n".join(summarize(d))
        assert "brain mine: match strength measured (lexical): used by the gate" in text
        assert "brain locus: match strength" not in text
    finally:
        d.close()
    d = load(cfg(tmp_path, '[gate]\nmatch_strength = false\n'
                           '[brains.mine]\nkind = "demo-ompa"\nmatch_strength = "lexical"\n'))
    try:
        assert "not used: [gate] match_strength = false" in "\n".join(summarize(d))
    finally:
        d.close()


def test_check_does_not_claim_to_measure_a_value_the_router_does_not_know(tmp_path):
    (tmp_path / "semantic.py").write_text(
        "from cortex.adapters.base import Brain\n"
        "class Mine(Brain):\n"
        "    match_strength = 'semantic'\n"
        "    def search(self, query, limit=5):\n        return []\n")
    path = tmp_path / "c.toml"
    path.write_text('[brains.eng]\nkind = "python"\nclass = "semantic:Mine"\n')
    d = load(path)
    try:
        text = "\n".join(summarize(d))
        assert "match strength measured" not in text
        assert "match_strength = 'semantic' is not one the router measures" in text
    finally:
        d.close()
