"""A stand-in for cuBLASLt's decoding of a pinned algorithm, for the tests that make their pins up (not collected).

An export says what each cuBLASLt pin is made of (``selection.json``, ``tilefish._selection``): on the device, the nine configuration attributes
cuBLASLt reads back from the pin. The tests that pin without a device (made-up 128 hex digits) read them with :func:`decode` instead (``conftest``
installs it for every test not marked ``gpu``), and :func:`encode` makes the pin of a configuration that :func:`decode` reads back as it.
"""

import struct

ORDER = ("id", "tile_id", "stages_id", "splitk_num", "reduction_scheme", "cta_swizzling", "custom_option")


def decode(algo):
    """The nine attributes of a pin: the first seven 32-bit words in :data:`ORDER`, the eighth's halves the inner and the cluster shape."""
    words = struct.unpack("<16I", bytes.fromhex(algo))
    out = {name: words[i] & 0x7FFFFFFF for i, name in enumerate(ORDER)}
    out["inner_shape_id"] = words[7] & 0xFFFF
    out["cluster_shape_id"] = words[7] >> 16
    return out


def encode(config):
    """The 128 hex digits :func:`decode` reads back as ``config``."""
    words = [config[name] for name in ORDER] + [config["inner_shape_id"] | config["cluster_shape_id"] << 16] + [0] * 8
    return struct.pack("<16I", *words).hex()
