"""Bearer-token authentication (`cortex.auth`)."""
import hmac
import json

import pytest

from cortex.auth import MIN_TOKEN_LENGTH, TokenAuth, new_token, token_digest

ACME = "acme-token-0123456789abcdef"
GLOBEX = "globex-token-0123456789abcdef"


def auth(**kwargs):
    return TokenAuth({"acme": ACME, "globex": GLOBEX}, **kwargs)


def test_token_maps_to_its_principal():
    a = auth()
    assert a.authenticate(f"Bearer {ACME}") == "acme"
    assert a.authenticate(f"Bearer {GLOBEX}") == "globex"
    assert a.principals() == ["acme", "globex"]


@pytest.mark.parametrize("header", [
    None, "", "Bearer", "Bearer ", f"Basic {ACME}", ACME, f"Bearer {ACME}x", f"Bearer x{ACME}",
    f"Bearer {ACME[:-1]}", f"Bearer {ACME} extra", f"Bearer {ACME.upper()}", "Bearer \u0000",
    f"Token {ACME}", b"Bearer " + ACME.encode(), 12345, f"Bearer {ACME}\n{GLOBEX}",
])
def test_everything_else_is_rejected_the_same_way(header):
    assert auth().authenticate(header) is None


def test_scheme_is_case_insensitive_and_padding_is_tolerated():
    a = auth()
    assert a.authenticate(f"bearer {ACME}") == "acme"
    assert a.authenticate(f"BEARER   {ACME}  ") == "acme"


def test_several_tokens_for_one_principal_support_rotation():
    old, new = new_token(), new_token()
    a = TokenAuth({"acme": [old, new]})
    assert a.authenticate(f"Bearer {old}") == a.authenticate(f"Bearer {new}") == "acme"


def test_config_can_hold_digests_instead_of_tokens():
    a = TokenAuth({"acme": token_digest(ACME)})
    assert a.authenticate(f"Bearer {ACME}") == "acme"
    # The digest is not itself a credential.
    assert a.authenticate(f"Bearer {token_digest(ACME)}") is None
    with pytest.raises(ValueError):
        TokenAuth({"acme": "sha256:not-hex"})
    with pytest.raises(ValueError):
        TokenAuth({"acme": "sha256:abcd"})


def test_tokens_are_not_kept_in_the_object():
    a = auth()
    assert ACME not in repr(vars(a)) and GLOBEX not in repr(vars(a))


@pytest.mark.parametrize("tokens", [
    {}, {"acme": "short"}, {"acme": "x" * (MIN_TOKEN_LENGTH - 1)}, {"acme": []},
    {"acme": "has a space in the token"}, {"": ACME}, {"  ": ACME}, {"acme": 12345678901234567},
    {"acme": ACME, "globex": ACME},  # one token, two principals
])
def test_weak_or_ambiguous_configuration_is_refused(tokens):
    with pytest.raises(ValueError):
        TokenAuth(tokens)


def test_admins_must_be_known_principals():
    assert auth(admins=["acme"]).is_admin("acme")
    assert not auth(admins=["acme"]).is_admin("globex")
    assert not auth(admins=["acme"]).is_admin(None)
    with pytest.raises(ValueError):
        auth(admins=["nobody"])


def test_every_stored_token_is_compared_in_constant_time(monkeypatch):
    calls = []
    real = hmac.compare_digest

    def spy(a, b):
        calls.append(1)
        return real(a, b)

    monkeypatch.setattr("cortex.auth.hmac.compare_digest", spy)
    a = TokenAuth({"p1": new_token(), "p2": new_token(), "acme": ACME, "p4": new_token()})
    assert a.authenticate(f"Bearer {ACME}") == "acme"
    assert len(calls) == 4          # no early exit on the match
    calls.clear()
    assert a.authenticate("Bearer wrong-wrong-wrong-wrong") is None
    assert len(calls) == 4


def test_from_file(tmp_path):
    path = tmp_path / "tokens.json"
    path.touch(mode=0o600)
    path.write_text(json.dumps({"tokens": {"acme": ACME, "ops": [GLOBEX]}, "admins": ["ops"]}))
    a = TokenAuth.from_file(path)
    assert a.authenticate(f"Bearer {ACME}") == "acme" and a.is_admin("ops")
    path.write_text(json.dumps({"acme": ACME}))  # the bare tokens object
    assert TokenAuth.from_file(path).authenticate(f"Bearer {ACME}") == "acme"
    path.write_text(json.dumps(["acme", ACME]))
    with pytest.raises(ValueError):
        TokenAuth.from_file(path)
    path.write_text(json.dumps({"tokens": ["acme"]}))
    with pytest.raises(ValueError):
        TokenAuth.from_file(path)


def test_new_token_is_long_and_unique():
    tokens = {new_token() for _ in range(50)}
    assert len(tokens) == 50 and all(len(t) >= 32 for t in tokens)
    assert TokenAuth({"acme": new_token()})


def test_errors_never_print_a_key_or_a_value():
    # Written the wrong way round, the secret sits where the name should be.
    secret = "s3cr3t-token-that-must-not-leak"
    for bad in ({secret: "acme"},                       # reversed, short "token"
                {"acme": secret, secret: secret},       # token reused as a principal
                {"acme": "short-" + secret[:4]},
                {"acme": secret + " with space"},
                {"acme": secret, "x" * 200: secret + "2"},
                {"acme": "sha256:" + secret}):
        with pytest.raises(ValueError) as err:
            TokenAuth(bad)
        assert secret not in str(err.value) and secret[:8] not in str(err.value)
        assert "entry" in str(err.value)
    with pytest.raises(ValueError) as err:
        TokenAuth({"acme": ACME}, admins=[secret])
    assert secret not in str(err.value)


@pytest.mark.parametrize("principal", ["acme ", " acme", "ac me", "acme\n", "", "x" * 129, "ac\x00me"])
def test_principal_names_are_validated(principal):
    with pytest.raises(ValueError):
        TokenAuth({principal: ACME})


def test_digest_prefix_is_recognised_in_any_case_and_near_misses_are_refused():
    digest = token_digest(ACME)
    for spelled in (digest, digest.upper().replace("SHA256:", "SHA256:"), "Sha256:" + digest[7:]):
        a = TokenAuth({"acme": spelled})
        assert a.authenticate(f"Bearer {ACME}") == "acme"
        assert a.authenticate(f"Bearer {spelled}") is None  # the stored string is no credential
    for near_miss in ("sha-256:" + digest[7:], "sha512:" + "a" * 128, "SHA1:" + "a" * 40,
                      "sha256:" + digest[7:-2]):
        with pytest.raises(ValueError):
            TokenAuth({"acme": near_miss})


@pytest.mark.parametrize("token", ["tökén-0123456789abcdef", "token-\u2603-0123456789abc",
                                    "token-\x7f-0123456789abcdef"])
def test_tokens_an_http_header_cannot_carry_are_refused(token):
    with pytest.raises(ValueError):
        TokenAuth({"acme": token})


def test_flat_file_with_an_admins_key_is_refused(tmp_path):
    # It would create a principal called "admins" whose tokens are the names.
    path = tmp_path / "tokens.json"
    path.touch(mode=0o600)
    path.write_text(json.dumps({"acme": ACME, "admins": ["operations-team-lead"]}))
    with pytest.raises(ValueError, match="admins"):
        TokenAuth.from_file(path)


def test_file_holding_clear_tokens_warns_when_others_can_read_it(tmp_path):
    import os
    import warnings
    if os.name != "posix":
        pytest.skip("POSIX permissions")
    path = tmp_path / "tokens.json"
    path.write_text(json.dumps({"acme": ACME}))
    path.chmod(0o644)
    with pytest.warns(RuntimeWarning, match="readable by other users"):
        TokenAuth.from_file(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        path.chmod(0o600)
        TokenAuth.from_file(path)
        path.chmod(0o644)
        path.write_text(json.dumps({"acme": token_digest(ACME)}))  # digests are not credentials
        TokenAuth.from_file(path)


def test_admins_in_a_file_may_be_absent_or_null_but_must_be_a_list_of_names(tmp_path):
    path = tmp_path / "tokens.json"
    path.touch(mode=0o600)
    for admins, ok in ((None, True), ([], True), (["acme"], True), ("acme", False),
                       ({"acme": True}, False), ([1], False)):
        path.write_text(json.dumps({"tokens": {"acme": ACME}, "admins": admins}))
        if ok:
            assert TokenAuth.from_file(path).is_admin("acme") is bool(admins)
        else:
            with pytest.raises(ValueError, match="admins"):
                TokenAuth.from_file(path)


# ── hostile tokens files ─────────────────────────────────────────────────────


def test_a_tokens_file_that_is_special_huge_or_deeply_nested_is_a_value_error(tmp_path):
    import os

    fifo = tmp_path / "fifo.json"
    os.mkfifo(fifo)
    for special in (fifo, "/dev/zero", "/dev/null", tmp_path):
        with pytest.raises(ValueError, match="not a regular file"):
            TokenAuth.from_file(special)
    huge = tmp_path / "huge.json"
    huge.write_text('{"tokens": {"a": "' + "x" * (1 << 20) + '"}}')
    with pytest.raises(ValueError, match="larger than"):
        TokenAuth.from_file(huge)
    deep = tmp_path / "deep.json"
    deep.write_text("[" * 100_000)
    with pytest.raises(ValueError, match="not a readable JSON file"):
        TokenAuth.from_file(deep)
    binary = tmp_path / "bin.json"
    binary.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ValueError, match="not a readable JSON file"):
        TokenAuth.from_file(binary)


def test_a_tokens_file_anyone_can_write_is_warned_about_even_if_it_holds_only_digests(tmp_path):
    import os
    import warnings

    from cortex.auth import token_digest
    path = tmp_path / "tokens.json"
    path.write_text(json.dumps({"tokens": {"a": token_digest("a-token-0123456789abcdef")}}))
    os.chmod(path, 0o666)
    with pytest.warns(RuntimeWarning, match="writable by every user"):
        TokenAuth.from_file(path)
    os.chmod(path, 0o600)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TokenAuth.from_file(path)
