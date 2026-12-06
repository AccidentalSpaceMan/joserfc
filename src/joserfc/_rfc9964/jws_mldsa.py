"""ML-DSA JWS algorithms, RFC 9964 Section 5.

"ML-DSA-44", "ML-DSA-65" and "ML-DSA-87" use pure ML-DSA (FIPS 204) with an
empty context string. HashML-DSA (pre-hashing) is not defined for JOSE, so it
is not offered here.

https://www.rfc-editor.org/rfc/rfc9964#section-5
"""

from typing import Any

from cryptography.exceptions import InvalidSignature

from .._rfc7515.model import JWSAlgModel
from .akp_key import HAS_MLDSA, MLDSA_ALGORITHMS, AKPKey, LiteralAKPAlgorithms

__all__ = ["MLDSAAlgorithm", "MLDSA44", "MLDSA65", "MLDSA87", "JWS_ALGORITHMS"]


class MLDSAAlgorithm(JWSAlgModel):
    key_type = "AKP"

    def __init__(self, name: LiteralAKPAlgorithms):
        self.name = name
        self.description = f"{name} as described in FIPS 204"

    # JWSAlgModel.check_key already rejects a key whose "alg" differs from
    # this algorithm, and every AKP key carries "alg", so an ML-DSA-44 key
    # can never be used for an ML-DSA-65 signature.

    def sign(self, msg: bytes, key: AKPKey) -> bytes:
        op_key: Any = key.get_op_key("sign")
        # RFC 9964 Section 5: "The ctx parameter MUST be the empty string"
        return bytes(op_key.sign(msg))

    def verify(self, msg: bytes, sig: bytes, key: AKPKey) -> bool:
        op_key: Any = key.get_op_key("verify")
        try:
            op_key.verify(sig, msg)
            return True
        except InvalidSignature:
            return False


MLDSA44 = MLDSAAlgorithm("ML-DSA-44")
MLDSA65 = MLDSAAlgorithm("ML-DSA-65")
MLDSA87 = MLDSAAlgorithm("ML-DSA-87")

#: Registered only when the installed ``cryptography`` supports ML-DSA.
JWS_ALGORITHMS: list[MLDSAAlgorithm] = [MLDSA44, MLDSA65, MLDSA87] if HAS_MLDSA else []

assert [alg.name for alg in (MLDSA44, MLDSA65, MLDSA87)] == list(MLDSA_ALGORITHMS)
