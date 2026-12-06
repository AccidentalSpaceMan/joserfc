from unittest import TestCase

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric import mldsa

from joserfc import jws, jwt
from joserfc.errors import (
    BadSignatureError,
    InvalidKeyTypeError,
    UnsupportedAlgorithmError,
    UnsupportedKeyAlgorithmError,
    UnsupportedKeyOperationError,
)
from joserfc.jwk import AKPKey, ECKey, KeySet
from joserfc.util import urlsafe_b64decode, urlsafe_b64encode

ALGORITHMS = ["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"]
# FIPS 204 Table 2: signature sizes in bytes
SIGNATURE_SIZES = {"ML-DSA-44": 2420, "ML-DSA-65": 3309, "ML-DSA-87": 4627}


class TestMLDSA(TestCase):
    keys = {alg: AKPKey.generate_key(alg) for alg in ALGORITHMS}

    def test_jwt_round_trip(self):
        for alg in ALGORITHMS:
            key = self.keys[alg]
            public_key = AKPKey.import_key(key.as_dict())
            token = jwt.encode({"alg": alg}, {"sub": "alice"}, key, algorithms=[alg])
            decoded = jwt.decode(token, public_key, algorithms=[alg])
            self.assertEqual(decoded.header["alg"], alg)
            self.assertEqual(decoded.claims, {"sub": "alice"})

    def test_signature_size(self):
        for alg in ALGORITHMS:
            value = jws.serialize_compact({"alg": alg}, b"hello", self.keys[alg], algorithms=[alg])
            signature = urlsafe_b64decode(value.split(".")[2].encode())
            self.assertEqual(len(signature), SIGNATURE_SIZES[alg])

    def test_uses_empty_context(self):
        # RFC 9964 Section 5: the ML-DSA context string MUST be empty
        key = self.keys["ML-DSA-44"]
        value = jws.serialize_compact({"alg": "ML-DSA-44"}, b"hello", key, algorithms=["ML-DSA-44"])
        header, payload, sig = value.split(".")
        signing_input = f"{header}.{payload}".encode()
        native = key.public_key
        native.verify(urlsafe_b64decode(sig.encode()), signing_input)
        self.assertRaises(InvalidSignature, native.verify, urlsafe_b64decode(sig.encode()), signing_input, b"ctx")

    def test_verifies_signature_made_outside_joserfc(self):
        native = mldsa.MLDSA65PrivateKey.generate()
        header = urlsafe_b64encode(b'{"alg":"ML-DSA-65"}').decode()
        payload = urlsafe_b64encode(b"hello").decode()
        sig = native.sign(f"{header}.{payload}".encode())
        value = f"{header}.{payload}.{urlsafe_b64encode(sig).decode()}"
        key = AKPKey.import_key(native.public_key())
        self.assertEqual(jws.deserialize_compact(value, key, algorithms=["ML-DSA-65"]).payload, b"hello")

    def test_not_allowed_by_default(self):
        # like ES512 or EdDSA, ML-DSA must be allowed explicitly with ``algorithms``
        key = self.keys["ML-DSA-65"]
        self.assertRaises(UnsupportedAlgorithmError, jwt.encode, {"alg": "ML-DSA-65"}, {}, key)
        token = jwt.encode({"alg": "ML-DSA-65"}, {}, key, algorithms=["ML-DSA-65"])
        self.assertRaises(UnsupportedAlgorithmError, jwt.decode, token, key)

    def test_key_alg_must_match(self):
        key44 = self.keys["ML-DSA-44"]
        self.assertRaises(
            UnsupportedKeyAlgorithmError, jwt.encode, {"alg": "ML-DSA-65"}, {}, key44, algorithms=["ML-DSA-65"]
        )
        token = jwt.encode({"alg": "ML-DSA-65"}, {}, self.keys["ML-DSA-65"], algorithms=["ML-DSA-65"])
        self.assertRaises(UnsupportedKeyAlgorithmError, jwt.decode, token, key44, algorithms=["ML-DSA-65"])

    def test_wrong_key_type(self):
        ec_key = ECKey.generate_key("P-256")
        self.assertRaises(InvalidKeyTypeError, jwt.encode, {"alg": "ML-DSA-44"}, {}, ec_key, algorithms=["ML-DSA-44"])
        token = jwt.encode({"alg": "ES256"}, {}, ec_key, algorithms=["ES256"])
        self.assertRaises(InvalidKeyTypeError, jwt.decode, token, self.keys["ML-DSA-44"], algorithms=["ES256"])

    def test_public_key_cannot_sign(self):
        public_key = AKPKey.import_key(self.keys["ML-DSA-44"].as_dict())
        self.assertRaises(
            UnsupportedKeyOperationError, jwt.encode, {"alg": "ML-DSA-44"}, {}, public_key, algorithms=["ML-DSA-44"]
        )

    def test_tampering_is_detected(self):
        for alg in ALGORITHMS:
            key = self.keys[alg]
            header, payload, sig = jwt.encode({"alg": alg}, {"scope": "read"}, key, algorithms=[alg]).split(".")
            other_payload = jwt.encode({"alg": alg}, {"scope": "admin"}, key, algorithms=[alg]).split(".")[1]
            self.assertRaises(BadSignatureError, jwt.decode, f"{header}.{other_payload}.{sig}", key, algorithms=[alg])
            raw = bytearray(urlsafe_b64decode(sig.encode()))
            raw[0] ^= 1
            bad_sig = urlsafe_b64encode(bytes(raw)).decode()
            self.assertRaises(BadSignatureError, jwt.decode, f"{header}.{payload}.{bad_sig}", key, algorithms=[alg])

    def test_another_key_is_rejected(self):
        token = jwt.encode({"alg": "ML-DSA-44"}, {}, self.keys["ML-DSA-44"], algorithms=["ML-DSA-44"])
        other = AKPKey.generate_key("ML-DSA-44")
        self.assertRaises(BadSignatureError, jwt.decode, token, other, algorithms=["ML-DSA-44"])

    def test_key_set_by_kid_and_algorithm(self):
        keys = KeySet(
            [
                ECKey.generate_key("P-256", parameters={"kid": "ec"}),
                AKPKey.generate_key("ML-DSA-65", parameters={"kid": "pq"}),
            ]
        )
        token = jwt.encode({"alg": "ML-DSA-65", "kid": "pq"}, {"sub": "a"}, keys, algorithms=["ML-DSA-65"])
        public_keys = KeySet.import_key_set(keys.as_dict())
        self.assertEqual(jwt.decode(token, public_keys, algorithms=["ML-DSA-65"]).claims, {"sub": "a"})
        # without a kid, a key is picked by its algorithm's key type
        token = jwt.encode({"alg": "ML-DSA-65"}, {"sub": "b"}, keys, algorithms=["ML-DSA-65"])
        self.assertEqual(jwt.decode(token, public_keys, algorithms=["ML-DSA-65"]).claims, {"sub": "b"})

    def test_general_json_with_classical_and_pq_signatures(self):
        # A transition ("hybrid") pattern needing no new algorithm: one payload
        # signed with both ES256 and ML-DSA-65 in a general JWS JSON serialization.
        keys = KeySet(
            [
                ECKey.generate_key("P-256", parameters={"kid": "ec"}),
                AKPKey.generate_key("ML-DSA-65", parameters={"kid": "pq"}),
            ]
        )
        members = [
            {"protected": {"alg": "ES256"}, "header": {"kid": "ec"}},
            {"protected": {"alg": "ML-DSA-65"}, "header": {"kid": "pq"}},
        ]
        algorithms = ["ES256", "ML-DSA-65"]
        value = jws.serialize_json(members, b"hello", keys, algorithms=algorithms)
        self.assertEqual(len(value["signatures"]), 2)
        public_keys = KeySet.import_key_set(keys.as_dict())
        obj = jws.deserialize_json(value, public_keys, algorithms=algorithms)
        self.assertEqual(obj.payload, b"hello")
        # breaking only the ML-DSA signature makes the whole object fail
        value["signatures"][1]["signature"] = value["signatures"][0]["signature"]
        self.assertRaises(BadSignatureError, jws.deserialize_json, value, public_keys, algorithms=algorithms)
