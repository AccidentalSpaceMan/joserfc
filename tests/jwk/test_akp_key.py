import hashlib
from unittest import TestCase, mock

from cryptography.hazmat.primitives.asymmetric import mldsa

from joserfc import jwk
from joserfc._rfc9964 import akp_key
from joserfc.errors import InvalidKeyTypeError, KeyParameterError, MissingKeyError, UnsupportedKeyAlgorithmError
from joserfc.jwk import AKPKey, ECKey, JWKRegistry, KeySet, OctKey, OKPKey, RSAKey
from joserfc.util import urlsafe_b64decode, urlsafe_b64encode

ALGORITHMS = ["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"]
PUBLIC_KEY_SIZES = {"ML-DSA-44": 1312, "ML-DSA-65": 1952, "ML-DSA-87": 2592}

# SHA-256 of the raw public key derived from the all-zero 32-byte seed.
# Computed independently with OpenSSL 3.5:
#   openssl genpkey -algorithm ML-DSA-44 -pkeyopt hexseed:00...00 | openssl pkey -pubout -outform DER
# taking the last 1312/1952/2592 bytes of the SubjectPublicKeyInfo.
ZERO_SEED_PUB_SHA256 = {
    "ML-DSA-44": "eb4e7302842153b0fa19e8620739ad258af4929c26dd89079a7ec7d4282208e1",
    "ML-DSA-65": "085ba380ff386dd52e42349c6eb88489d6058ea541a4e3fb0dce9a3fd1f7a911",
    "ML-DSA-87": "1d4a461707fc50a7ec93a9c02454778a8b82321ca460eea345e7bbfaff38a3aa",
}
ZERO_SEED = urlsafe_b64encode(bytes(32)).decode()


def zero_seed_jwk(alg: str) -> dict[str, str]:
    native = {
        "ML-DSA-44": mldsa.MLDSA44PrivateKey,
        "ML-DSA-65": mldsa.MLDSA65PrivateKey,
        "ML-DSA-87": mldsa.MLDSA87PrivateKey,
    }[alg].from_seed_bytes(bytes(32))
    pub = urlsafe_b64encode(native.public_key().public_bytes_raw()).decode()
    return {"kty": "AKP", "alg": alg, "pub": pub, "priv": ZERO_SEED}


class TestAKPKey(TestCase):
    def test_generate_keys(self):
        for alg in ALGORITHMS:
            key = AKPKey.generate_key(alg)
            self.assertTrue(key.is_private)
            self.assertEqual(key.algorithm, alg)
            self.assertEqual(key.alg, alg)
            data = key.as_dict(private=True)
            self.assertEqual(data["kty"], "AKP")
            self.assertEqual(len(urlsafe_b64decode(data["pub"].encode())), PUBLIC_KEY_SIZES[alg])
            self.assertEqual(len(urlsafe_b64decode(data["priv"].encode())), 32)

    def test_generate_default_and_public(self):
        self.assertEqual(AKPKey.generate_key().algorithm, "ML-DSA-65")
        self.assertEqual(AKPKey.generate_key(None).algorithm, "ML-DSA-65")
        public_key = AKPKey.generate_key("ML-DSA-44", private=False)
        self.assertFalse(public_key.is_private)
        self.assertIsNone(public_key.private_key)
        self.assertNotIn("priv", public_key.as_dict())
        self.assertRaises(ValueError, public_key.as_dict, private=True)
        self.assertIsNotNone(AKPKey.generate_key(auto_kid=True).kid)

    def test_generate_invalid_alg(self):
        self.assertRaises(KeyParameterError, AKPKey.generate_key, "ML-DSA-128")
        self.assertRaises(KeyParameterError, AKPKey.generate_key, "Ed25519")

    def test_registry(self):
        key = jwk.generate_key("AKP", "ML-DSA-44")
        self.assertIsInstance(key, AKPKey)
        self.assertIsInstance(JWKRegistry.generate_key("AKP"), AKPKey)
        imported = jwk.import_key(key.as_dict(private=True))
        self.assertIsInstance(imported, AKPKey)
        self.assertEqual(imported, key)

    def test_known_answer_from_zero_seed(self):
        for alg in ALGORITHMS:
            key = AKPKey.import_key(zero_seed_jwk(alg))
            pub = urlsafe_b64decode(key.as_dict()["pub"].encode())
            self.assertEqual(hashlib.sha256(pub).hexdigest(), ZERO_SEED_PUB_SHA256[alg])

    def test_round_trip_private_and_public(self):
        for alg in ALGORITHMS:
            key = AKPKey.generate_key(alg, parameters={"kid": "k1", "use": "sig"})
            private_dict = key.as_dict(private=True)
            public_dict = key.as_dict()
            self.assertEqual(AKPKey.import_key(private_dict).as_dict(private=True), private_dict)
            public_key = AKPKey.import_key(public_dict)
            self.assertFalse(public_key.is_private)
            self.assertEqual(public_key.as_dict(), public_dict)
            self.assertEqual(public_key.thumbprint(), key.thumbprint())

    def test_alg_is_required(self):
        data = zero_seed_jwk("ML-DSA-44")
        del data["alg"]
        self.assertRaises(KeyParameterError, AKPKey.import_key, data)

    def test_unsupported_alg(self):
        data = zero_seed_jwk("ML-DSA-44")
        self.assertRaises(KeyParameterError, AKPKey.import_key, {**data, "alg": "SLH-DSA-SHA2-128s"})

    def test_seed_must_be_32_bytes(self):
        data = zero_seed_jwk("ML-DSA-44")
        for size in (0, 31, 33, 2560):
            priv = urlsafe_b64encode(bytes(size)).decode()
            self.assertRaises(KeyParameterError, AKPKey.import_key, {**data, "priv": priv})

    def test_pub_must_match_priv(self):
        for alg in ALGORITHMS:
            a = AKPKey.generate_key(alg).as_dict(private=True)
            b = AKPKey.generate_key(alg).as_dict(private=True)
            self.assertRaises(KeyParameterError, AKPKey.import_key, {**a, "pub": b["pub"]})

    def test_alg_must_match_key_material(self):
        # an ML-DSA-44 public key labelled ML-DSA-65 has the wrong length
        data = AKPKey.generate_key("ML-DSA-44").as_dict()
        self.assertRaises(KeyParameterError, AKPKey.import_key, {**data, "alg": "ML-DSA-65"})
        # a private seed labelled with another parameter set derives a different "pub"
        data = zero_seed_jwk("ML-DSA-44")
        self.assertRaises(KeyParameterError, AKPKey.import_key, {**data, "alg": "ML-DSA-87"})
        # extra parameters must not relabel a native key
        native = mldsa.MLDSA44PrivateKey.generate()
        self.assertRaises(KeyParameterError, AKPKey.import_key, native, {"alg": "ML-DSA-65"})
        self.assertRaises(KeyParameterError, AKPKey.import_key, data, {"alg": "ML-DSA-65"})

    def test_thumbprint_members(self):
        # RFC 9964 Section 6: the required members are "alg", "kty" and "pub".
        key = AKPKey.import_key(zero_seed_jwk("ML-DSA-44"), {"kid": "ignored", "use": "sig"})
        expected = jwk.thumbprint({"alg": key.alg, "kty": "AKP", "pub": key["pub"]})
        self.assertEqual(key.thumbprint(), expected)
        self.assertTrue(key.thumbprint_uri().endswith(expected))

    def test_import_native_keys(self):
        native = mldsa.MLDSA87PrivateKey.generate()
        key = AKPKey.import_key(native)
        self.assertTrue(key.is_private)
        self.assertEqual(key.algorithm, "ML-DSA-87")
        public_key = AKPKey.import_key(native.public_key())
        self.assertFalse(public_key.is_private)
        self.assertIs(public_key.public_key, public_key.raw_value)
        self.assertEqual(public_key.as_dict(), key.as_dict())

    def test_pem_round_trip(self):
        for alg in ALGORITHMS:
            key = AKPKey.generate_key(alg)
            private_pem = key.as_pem(private=True)
            public_pem = key.as_pem()
            self.assertEqual(AKPKey.import_key(private_pem).as_dict(private=True), key.as_dict(private=True))
            self.assertEqual(AKPKey.import_key(public_pem).as_dict(), key.as_dict())
            self.assertIsInstance(jwk.import_key(public_pem, "AKP"), AKPKey)
            der = key.as_der()
            self.assertEqual(AKPKey.import_key(der).as_dict(), key.as_dict())

    def test_encrypted_pem(self):
        key = AKPKey.generate_key("ML-DSA-44")
        pem = key.as_pem(private=True, password="secret")
        self.assertEqual(AKPKey.import_key(pem, password="secret"), key)

    def test_import_wrong_pem_type(self):
        rsa_pem = jwk.RSAKey.generate_key(2048).as_pem()
        self.assertRaises(InvalidKeyTypeError, AKPKey.import_key, rsa_pem)

    def test_implicit_pem_import_detects_akp(self):
        pem = AKPKey.generate_key("ML-DSA-44").as_pem()
        with self.assertWarns(Warning):
            key = jwk.import_key(pem)
        self.assertIsInstance(key, AKPKey)

    def test_key_set(self):
        keys = KeySet([AKPKey.generate_key("ML-DSA-44", parameters={"kid": "a"})])
        imported = KeySet.import_key_set(keys.as_dict())
        self.assertIsInstance(imported.get_by_kid("a"), AKPKey)

    def test_malformed_base64url_raises_key_parameter_error(self):
        data = zero_seed_jwk("ML-DSA-44")
        public = {k: v for k, v in data.items() if k != "priv"}
        cases = [
            {**public, "pub": public["pub"] + "="},  # padding
            {**public, "pub": "!!" + public["pub"][2:]},  # outside the alphabet
            {**public, "pub": "é" + public["pub"][1:]},  # not ASCII
            {**public, "pub": public["pub"][:-1] + "_"},  # non-zero trailing bits
            {**data, "priv": ZERO_SEED + "="},
            {**data, "priv": ZERO_SEED[:-1] + "B"},
            {**data, "pub": "!!" + data["pub"][2:]},
        ]
        for value in cases:
            self.assertRaises(KeyParameterError, AKPKey.import_key, value)

    def test_key_set_skips_unsupported_akp_alg(self):
        # RFC 7517 Section 5: one key we cannot use must not break the others
        ec_key = ECKey.generate_key("P-256", auto_kid=True)
        unknown = {"kty": "AKP", "alg": "FUTURE-1", "pub": "AAAA"}
        key_set = KeySet.import_key_set({"keys": [unknown, ec_key.as_dict(private=False), zero_seed_jwk("ML-DSA-44")]})
        self.assertEqual([key.key_type for key in key_set.keys], ["EC", "AKP"])
        self.assertEqual(key_set.keys[0].thumbprint(), ec_key.thumbprint())
        self.assertRaises(MissingKeyError, KeySet.import_key_set, {"keys": [unknown]})
        # importing that key on its own still reports why
        self.assertRaises(UnsupportedKeyAlgorithmError, jwk.import_key, unknown)

    def test_key_set_still_rejects_malformed_supported_key(self):
        bad = {**zero_seed_jwk("ML-DSA-44"), "pub": "AAAA"}
        self.assertRaises(KeyParameterError, KeySet.import_key_set, {"keys": [bad]})

    def test_classical_key_cannot_claim_mldsa(self):
        classical = [
            ECKey.generate_key("P-256"),
            OKPKey.generate_key("Ed25519"),
            RSAKey.generate_key(2048),
            OctKey.generate_key(256),
        ]
        for key in classical:
            for alg in ALGORITHMS:
                data = {**key.as_dict(private=True), "alg": alg}
                self.assertRaises(UnsupportedKeyAlgorithmError, jwk.import_key, data)
        # in a set, the mislabelled key is skipped like any other unusable key
        mislabelled = {**classical[0].as_dict(private=False), "alg": "ML-DSA-44"}
        key_set = KeySet.import_key_set({"keys": [mislabelled, zero_seed_jwk("ML-DSA-44")]})
        self.assertEqual([key.key_type for key in key_set.keys], ["AKP"])

    def test_without_mldsa_support(self):
        # cryptography builds older than ML-DSA support must fail clearly, not crash
        with mock.patch.object(akp_key, "HAS_MLDSA", False):
            self.assertRaises(InvalidKeyTypeError, AKPKey.generate_key, "ML-DSA-44")
            self.assertRaises(InvalidKeyTypeError, AKPKey.import_key, zero_seed_jwk("ML-DSA-44"))
            self.assertFalse(akp_key.AKPBinding.check_cryptography_key(object()))
