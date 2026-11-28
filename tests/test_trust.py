from cortex import DEFAULT_POLICY, Trust, TrustPolicy, TrustRule


def test_default_policy_classifies_known_prefixes():
    assert DEFAULT_POLICY.classify("people/alice") == Trust.INTERNAL
    assert DEFAULT_POLICY.classify("email/2026/abc") == Trust.EXTERNAL
    assert DEFAULT_POLICY.classify("shared/team-notes") == Trust.SHARED


def test_unknown_origin_falls_to_default():
    assert DEFAULT_POLICY.classify("random/thing") == Trust.UNTRUSTED


def test_rules_match_in_order():
    p = TrustPolicy(
        rules=[TrustRule("a/*", Trust.INTERNAL), TrustRule("*", Trust.UNTRUSTED)],
        default=Trust.EXTERNAL,
    )
    assert p.classify("a/x") == Trust.INTERNAL
    assert p.classify("b/x") == Trust.UNTRUSTED  # wildcard rule wins over default


def test_trust_rank_ordering():
    assert Trust.SYSTEM.rank < Trust.INTERNAL.rank < Trust.EXTERNAL.rank < Trust.UNTRUSTED.rank


def test_from_dict_roundtrip():
    p = TrustPolicy.from_dict({
        "default": "external",
        "rules": [{"pattern": "kg/*", "tier": "internal"}],
    })
    assert p.default == Trust.EXTERNAL
    assert p.classify("kg/alice") == Trust.INTERNAL
