"""The ``AKP`` (Algorithm Key Pair) key type, defined by RFC 9964 for ML-DSA.

An AKP JWK names its algorithm in the REQUIRED ``alg`` member, carries the raw
FIPS 204 public key in ``pub`` and, for a private key, only the 32-byte seed in
``priv``. Expanded ML-DSA private keys are not allowed.

https://www.rfc-editor.org/rfc/rfc9964
"""

from functools import cached_property
from typing import Any, Literal, NotRequired, Self, TypedDict, cast

from .._rfc7517.models import AsymmetricKey
from .._rfc7517.pem import CryptographyBinding, import_from_pem_key
from .._rfc7517.types import AnyKey, DictKey, KeyParameters
from ..errors import InvalidKeyTypeError, KeyParameterError, UnsupportedKeyAlgorithmError
from ..registry import KeyParameter
from ..util import to_bytes, urlsafe_b64decode, urlsafe_b64encode

try:
    from cryptography.hazmat.primitives.asymmetric.mldsa import (
        MLDSA44PrivateKey,
        MLDSA44PublicKey,
        MLDSA65PrivateKey,
        MLDSA65PublicKey,
        MLDSA87PrivateKey,
        MLDSA87PublicKey,
    )

    HAS_MLDSA = True
except ImportError:  # pragma: no cover - cryptography built without ML-DSA
    HAS_MLDSA = False

__all__ = ["AKPKey", "AKPDictKey", "HAS_MLDSA", "MLDSA_ALGORITHMS", "LiteralAKPAlgorithms"]

LiteralAKPAlgorithms = Literal["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"]
MLDSA_ALGORITHMS: tuple[LiteralAKPAlgorithms, ...] = ("ML-DSA-44", "ML-DSA-65", "ML-DSA-87")

#: RFC 9964 Section 4: "the priv parameter MUST be the seed and MUST have a length of 32 bytes"
SEED_SIZE = 32

PublicAKPKey = Any  # MLDSA44PublicKey | MLDSA65PublicKey | MLDSA87PublicKey
PrivateAKPKey = Any  # MLDSA44PrivateKey | MLDSA65PrivateKey | MLDSA87PrivateKey


class AKPDictKey(TypedDict):
    alg: LiteralAKPAlgorithms
    pub: str
    priv: NotRequired[str]


def _require_mldsa() -> None:
    if not HAS_MLDSA:
        raise InvalidKeyTypeError("The installed 'cryptography' package does not support ML-DSA")


def _private_classes() -> dict[str, Any]:
    _require_mldsa()
    return {"ML-DSA-44": MLDSA44PrivateKey, "ML-DSA-65": MLDSA65PrivateKey, "ML-DSA-87": MLDSA87PrivateKey}


def _public_classes() -> dict[str, Any]:
    _require_mldsa()
    return {"ML-DSA-44": MLDSA44PublicKey, "ML-DSA-65": MLDSA65PublicKey, "ML-DSA-87": MLDSA87PublicKey}


def _check_alg(alg: Any) -> LiteralAKPAlgorithms:
    if alg not in MLDSA_ALGORITHMS:
        raise UnsupportedKeyAlgorithmError(f"Unsupported 'AKP' algorithm: '{alg}'")
    return cast(LiteralAKPAlgorithms, alg)


def _decode_member(name: str, value: str) -> bytes:
    try:
        return urlsafe_b64decode(to_bytes(value))
    except ValueError:  # includes binascii.Error
        # "from None" keeps the original error, which may quote the key, out of tracebacks
        raise KeyParameterError(f"'{name}' is not valid base64url") from None


def get_key_algorithm(key: PublicAKPKey | PrivateAKPKey) -> LiteralAKPAlgorithms:
    """Return the JOSE ``alg`` name of a native ML-DSA key."""
    _require_mldsa()
    if isinstance(key, (MLDSA44PrivateKey, MLDSA44PublicKey)):
        return "ML-DSA-44"
    if isinstance(key, (MLDSA65PrivateKey, MLDSA65PublicKey)):
        return "ML-DSA-65"
    if isinstance(key, (MLDSA87PrivateKey, MLDSA87PublicKey)):
        return "ML-DSA-87"
    raise InvalidKeyTypeError("Not an ML-DSA key")  # pragma: no cover


def _is_private(key: Any) -> bool:
    return HAS_MLDSA and isinstance(key, (MLDSA44PrivateKey, MLDSA65PrivateKey, MLDSA87PrivateKey))


class AKPBinding(CryptographyBinding):
    key_type = "AKP"

    @classmethod
    def check_cryptography_key(cls, native_key: Any) -> bool:
        if not HAS_MLDSA:
            return False
        return isinstance(
            native_key,
            (
                MLDSA44PrivateKey,
                MLDSA44PublicKey,
                MLDSA65PrivateKey,
                MLDSA65PublicKey,
                MLDSA87PrivateKey,
                MLDSA87PublicKey,
            ),
        )

    @classmethod
    def import_from_dict(cls, value: DictKey) -> Any:
        obj = cast(AKPDictKey, value)
        if "priv" in obj:
            return cls.import_private_key(obj)
        return cls.import_public_key(obj)

    @classmethod
    def import_from_bytes(cls, value: bytes, password: str | bytes | None = None) -> Any:
        # There is no SSH format for ML-DSA, so only PEM/DER are accepted.
        _require_mldsa()
        key = import_from_pem_key(value, to_bytes(password) if password is not None else None)
        if not cls.check_cryptography_key(key):
            raise InvalidKeyTypeError(f"Not a key of: '{cls.key_type}'")
        return key

    @classmethod
    def import_private_key(cls, obj: AKPDictKey) -> PrivateAKPKey:
        alg = _check_alg(obj["alg"])
        seed = _decode_member("priv", obj["priv"])
        # RFC 9964 Section 7.3: the seed length check MUST be performed.
        if len(seed) != SEED_SIZE:
            raise KeyParameterError(f"'priv' must be a {SEED_SIZE}-byte seed")
        key = _private_classes()[alg].from_seed_bytes(seed)
        pub = key.public_key().public_bytes_raw()
        if pub != _decode_member("pub", obj["pub"]):
            raise KeyParameterError("'pub' does not match 'priv'")
        return key

    @classmethod
    def import_public_key(cls, obj: AKPDictKey) -> PublicAKPKey:
        alg = _check_alg(obj["alg"])
        pub = _decode_member("pub", obj["pub"])
        try:
            return _public_classes()[alg].from_public_bytes(pub)
        except ValueError as error:
            raise KeyParameterError(f"'pub' {error}") from error

    @classmethod
    def export_private_key(cls, key: PrivateAKPKey) -> dict[str, str]:
        obj = cls.export_public_key(key.public_key())
        try:
            seed = key.private_bytes_raw()
        except ValueError as error:  # pragma: no cover - key loaded without its seed
            raise KeyParameterError("ML-DSA private key has no seed; RFC 9964 requires the seed") from error
        obj["priv"] = urlsafe_b64encode(seed).decode("utf-8")
        return obj

    @classmethod
    def export_public_key(cls, key: PublicAKPKey) -> dict[str, str]:
        return {
            "alg": get_key_algorithm(key),
            "pub": urlsafe_b64encode(key.public_bytes_raw()).decode("utf-8"),
        }


class AKPKey(AsymmetricKey[PrivateAKPKey, PublicAKPKey]):
    """Key class of the ``AKP`` (Algorithm Key Pair) key type, used for ML-DSA.

    .. code-block:: python

        from joserfc.jwk import AKPKey

        key = AKPKey.generate_key("ML-DSA-65")
    """

    key_type = "AKP"
    #: Registry definition for AKP Key
    #: https://www.rfc-editor.org/rfc/rfc9964#section-3
    value_registry = {
        "alg": KeyParameter("Algorithm", "str", private=False, required=True),
        "pub": KeyParameter("Public Key", "str", private=False, required=True),
        "priv": KeyParameter("Private Key", "str", private=True, required=False),
    }
    binding = AKPBinding

    def __init__(
        self,
        raw_value: PrivateAKPKey | PublicAKPKey,
        original_value: Any,
        parameters: KeyParameters | None = None,
    ):
        super().__init__(raw_value, original_value, parameters)
        # "alg" is part of the key: a caller must not relabel an ML-DSA-44 key as ML-DSA-65.
        if self.dict_value["alg"] != self.algorithm:
            raise KeyParameterError(f"'alg' must be '{self.algorithm}' for this key")

    @property
    def algorithm(self) -> LiteralAKPAlgorithms:
        """The ML-DSA parameter set of this key, e.g. ``"ML-DSA-65"``."""
        return get_key_algorithm(self.raw_value)

    @property
    def is_private(self) -> bool:
        return _is_private(self.raw_value)

    @cached_property
    def public_key(self) -> PublicAKPKey:
        if _is_private(self.raw_value):
            return self.raw_value.public_key()
        return self.raw_value

    @property
    def private_key(self) -> PrivateAKPKey | None:
        if _is_private(self.raw_value):
            return self.raw_value
        return None

    @classmethod
    def import_key(
        cls,
        value: AnyKey | PrivateAKPKey | PublicAKPKey,
        parameters: KeyParameters | None = None,
        password: str | bytes | None = None,
    ) -> Self:
        if cls.binding.check_cryptography_key(value):
            return cls(value, value, parameters)
        return super().import_key(value, parameters, password)

    @classmethod
    def generate_key(
        cls,
        alg: LiteralAKPAlgorithms | None = "ML-DSA-65",
        parameters: KeyParameters | None = None,
        private: bool = True,
        auto_kid: bool = False,
    ) -> Self:
        """Generate an ``AKPKey`` for the given ML-DSA parameter set.

        :param alg: "ML-DSA-44", "ML-DSA-65" (default) or "ML-DSA-87"
        :param parameters: extra parameter in JWK
        :param private: generate a private key or public key
        :param auto_kid: add ``kid`` automatically
        """
        alg = _check_alg("ML-DSA-65" if alg is None else alg)
        raw_key = _private_classes()[alg].generate()
        key = (
            cls(raw_key, raw_key, parameters)
            if private
            else cls(raw_key.public_key(), raw_key.public_key(), parameters)
        )
        if auto_kid:
            key.ensure_kid()
        return key
