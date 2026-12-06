"""RFC 9964 Appendix A.1: the published JOSE examples for ML-DSA-44/65/87.

ML-DSA signing is randomized ("hedged"), so these vectors are checked by
verification only. Every example key is the all-zero 32-byte seed; the fixture
keeps only the public parts and the tests rebuild the private key.
"""

from unittest import TestCase

from joserfc import jws
from joserfc.errors import BadSignatureError
from joserfc.jwk import AKPKey
from joserfc.util import urlsafe_b64encode
from tests.base import read_fixture

EXAMPLES = read_fixture("jws_rfc9964.json")["tests"]
PAYLOAD = "It’s a dangerous business, Frodo, going out your door.".encode()
ZERO_SEED = urlsafe_b64encode(bytes(32)).decode()


class TestRFC9964Examples(TestCase):
    def test_examples_cover_all_parameter_sets(self):
        self.assertEqual([e["alg"] for e in EXAMPLES], ["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"])

    def test_verify_published_signatures(self):
        for example in EXAMPLES:
            alg = example["alg"]
            key = AKPKey.import_key(example["jwk"])
            obj = jws.deserialize_compact(example["jws"], key, algorithms=[alg])
            self.assertEqual(obj.headers(), {"alg": alg, "kid": example["jwk"]["kid"]})
            self.assertEqual(obj.payload, PAYLOAD)

    def test_kid_is_rfc7638_thumbprint(self):
        # the examples' "kid" values are the thumbprints over "alg", "kty", "pub"
        for example in EXAMPLES:
            key = AKPKey.import_key(example["jwk"])
            self.assertEqual(key.thumbprint(), example["jwk"]["kid"])

    def test_zero_seed_derives_published_public_key(self):
        for example in EXAMPLES:
            private_key = AKPKey.import_key({**example["jwk"], "priv": ZERO_SEED})
            self.assertTrue(private_key.is_private)
            self.assertEqual(private_key["pub"], example["jwk"]["pub"])

    def test_our_signature_verifies_with_published_key(self):
        for example in EXAMPLES:
            alg = example["alg"]
            private_key = AKPKey.import_key({**example["jwk"], "priv": ZERO_SEED})
            value = jws.serialize_compact({"alg": alg}, PAYLOAD, private_key, algorithms=[alg])
            public_key = AKPKey.import_key(example["jwk"])
            self.assertEqual(jws.deserialize_compact(value, public_key, algorithms=[alg]).payload, PAYLOAD)

    def test_modified_payload_fails(self):
        for example in EXAMPLES:
            alg = example["alg"]
            header, _, signature = example["jws"].split(".")
            payload = urlsafe_b64encode(PAYLOAD.replace(b"Frodo", b"Sam")).decode()
            key = AKPKey.import_key(example["jwk"])
            self.assertRaises(
                BadSignatureError, jws.deserialize_compact, f"{header}.{payload}.{signature}", key, algorithms=[alg]
            )
