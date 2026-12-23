import base64
import json
from datetime import UTC, datetime, time, timedelta

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from orc_engine import cast

RAW = bytes(range(32))
KEY = ec.generate_private_key(ec.SECP256R1())


def _key_pem(encryption):
    return KEY.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, encryption).decode()


def _cert_pem():
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test")])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(KEY.public_key())
        .serial_number(1)
        .not_valid_before(now)
        .not_valid_after(now + timedelta(days=1))
        .sign(KEY, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.PEM).decode()


@pytest.mark.parametrize(("value", "expected"), [("00:00", time(0)), ("07:30", time(7, 30)), ("23:59", time(23, 59))])
def test_clock_parses_hh_mm(value, expected):
    assert cast.clock(value) == expected


@pytest.mark.parametrize("value", ["24:00", "12:60", "12", "12:30:00", "ab:cd", "-1:00", ""])
def test_clock_rejects_bad_time(value):
    with pytest.raises(ValueError, match="Invalid time"):
        cast.clock(value)


@pytest.mark.parametrize("value", ["a.b", "host.example.com", "x-1.example.org"])
def test_fqdn_accepts_dotted_name(value):
    assert cast.fqdn(value) == value


@pytest.mark.parametrize("value", ["localhost", "-bad.com", "bad-.com", "a..b", f"{'x' * 64}.com", f"{'a.' * 127}com"])
def test_fqdn_rejects_bad_name(value):
    with pytest.raises(ValueError, match="fqdn"):
        cast.fqdn(value)


@pytest.mark.parametrize(("value", "expected"), [("True", True), ("False", False)])
def test_bool_parses_exact_words(value, expected):
    assert cast.bool(value) is expected


@pytest.mark.parametrize("value", ["true", "1", "yes", ""])
def test_bool_rejects_other_words(value):
    with pytest.raises(ValueError, match="bool"):
        cast.bool(value)


def test_nonblank_rejects_empty():
    assert cast.nonblank("x") == "x"
    with pytest.raises(ValueError, match="nonblank"):
        cast.nonblank("")


@pytest.mark.parametrize("value", ["https://a.example/x", "http://a"])
def test_url_accepts_http_with_host(value):
    assert cast.url(value) == value


@pytest.mark.parametrize("value", ["ftp://a.example", "http://", "a.example"])
def test_url_rejects_other(value):
    with pytest.raises(ValueError, match="url"):
        cast.url(value)


def test_uuid_normalizes():
    assert cast.uuid("6B6A9C2E1C1C4C2A9C4A1E1F1A1B1C1D") == "6b6a9c2e-1c1c-4c2a-9c4a-1e1f1a1b1c1d"


def test_uuid_rejects_junk():
    with pytest.raises(ValueError, match="uuid"):
        cast.uuid("not-a-uuid")


@pytest.mark.parametrize("value", [base64.urlsafe_b64encode(RAW).decode(), base64.urlsafe_b64encode(RAW).decode().rstrip("=")])
def test_key32_decodes_with_or_without_pad(value):
    assert cast.key32(value) == RAW


@pytest.mark.parametrize("value", ["", "abc", base64.urlsafe_b64encode(bytes(31)).decode(), base64.b64encode(bytes([251] * 32)).decode()])
def test_key32_rejects_bad_key(value):
    with pytest.raises(ValueError, match="key32"):
        cast.key32(value)


def test_hex32_decodes_64_hex_digits():
    assert cast.hex32(RAW.hex()) == RAW


@pytest.mark.parametrize("value", [RAW.hex()[:-2], "zz" * 32, RAW.hex() + "00"])
def test_hex32_rejects_bad_hex(value):
    with pytest.raises(ValueError, match="hex32"):
        cast.hex32(value)


def test_instance_returns_matching_value():
    assert cast.instance(3, int) == 3


def test_instance_rejects_other_type():
    with pytest.raises(TypeError, match="expected int, got str"):
        cast.instance("3", int)


def test_module_imports_by_name():
    assert cast.module("json") is json


def test_module_rejects_missing():
    with pytest.raises(ValueError, match="Cannot load module"):
        cast.module("no_such_module_xyz")


def test_resolve_function_finds_callable():
    assert cast.resolve_function("json.dumps") is json.dumps


@pytest.mark.parametrize("value", ["json.no_such_fn", "nodots", "no_such_module_xyz.fn"])
def test_resolve_function_rejects_missing(value):
    with pytest.raises(ValueError, match="Cannot load function"):
        cast.resolve_function(value)


def test_resolve_function_rejects_non_callable():
    with pytest.raises(TypeError, match="not callable"):
        cast.resolve_function("os.sep")


def test_pem_key_loads_private_key():
    key = cast.pem_key(_key_pem(serialization.NoEncryption()))
    assert isinstance(key, ec.EllipticCurvePrivateKey)
    assert key.private_numbers() == KEY.private_numbers()


def test_pem_key_rejects_encrypted_key():
    with pytest.raises(ValueError, match="pem_key"):
        cast.pem_key(_key_pem(serialization.BestAvailableEncryption(b"pw")))


def test_pem_cert_loads_certificate():
    assert cast.pem_cert(_cert_pem()).serial_number == 1


@pytest.mark.parametrize("caster", [cast.pem_cert, cast.pem_key])
def test_pem_rejects_junk(caster):
    with pytest.raises(ValueError, match="Invalid parameter"):
        caster("not a pem")
