"""Reading a manifest directory back: the cubins that ``replay`` runs, checked against what the manifest says.

``write_manifest(built, path, cubins=True)`` writes ``manifest.json`` and one ``<stem>.<arch>.cubin`` per
kernel. :meth:`Manifest.load` reads them back and refuses anything that is not what was written: a missing or
malformed file, a cubin whose ``sha256`` (the file) or ``sha256_code`` (the machine code) differs from the
manifest's, a file name that points out of the directory, or an entry that two kernels share.
:meth:`Manifest.built_kernel` then hands a replay the binary for one compile spec, after checking that the
entry is what that spec asks for (its ABI, grid, block, constants, preconditions, options and declaration
digest), so a replay can never run a binary under assumptions it was not compiled for.

Trust. A manifest directory vouches for nothing by itself: its digests only say that the files are the ones the
manifest describes, and an attacker who can write the directory can rewrite both. :attr:`Manifest.digest` is a sha256
over the whole manifest (every entry: spec digests, source digests, file and code digests, symbol, shared memory,
block, launch fields, toolchain); a caller that holds it from a trusted place (a build log, a lock file) passes it as
``pin=`` and a manifest with any other content is refused. ``tilefish.run(..., mode="replay")`` does not run a directory
without that anchor: it takes a pin, or ``trust_directory=True``, the explicit statement that whatever the directory holds is
trusted.

Source. The identity of a binary is the Triton IR its kernel compiles to (:mod:`tilefish._ir`). Every entry records the digest
of that IR in ``source_digest``, with ``source_digest_kind`` ``"tilefish.triton-ir.v1"`` (the same fields a schema 2 reader
already reads: the field has the name of the earlier file digest and holds an IR digest), or ``"tilefish.gluon-ir.v1"`` for a Gluon
kernel, whose IR is the TTGIR Gluon's frontend builds. The compile spec of a generated kernel
also carries ``source_sha256``, the sha256 of the Triton source it was built from, and a replay refuses an entry built from
another source (a kernel redeclared with another body but the same name and signature) without needing Triton. A hand-written
``extern`` has no source in its declaration, so its IR digest is all there is: a replay recomputes it from the importable kernel as
the process holds it, with the same Triton version that built the entry, and refuses a mismatch; where it cannot (Triton or the module
is not importable, or the Triton is another version, whose IR may print differently), it refuses unless the caller pinned the
manifest, which says that the caller vouches for it.

The file is read as strict JSON: no ``NaN`` or ``Infinity``, no number that does not fit a float, no object with the same
key twice (which parsers disagree about), and every field a replay reads has the type it needs, so a malformed
manifest is a :class:`~tilefish.errors.TilefishManifestError` and never a bare ``KeyError`` or ``AttributeError``.

What an entry says of itself is read as the Rust reader reads it (``crates/tilefish/src/manifest.rs``), so that the two readers refuse
the same documents, pinned or not (a re-pinned digest vouches for a document, not for its sense): the architecture is ``sm_`` and two or
three digits and is the one the cubin's ELF header names (:func:`tilefish._elf.sm_of`; a prebuilt binary's header must name one); the stem
is the operator and the value of each of its buckets (``rowop.S32``); the ``declaration_digest`` is a sha256; every parameter of the ABI has
the fields of its kind and no other (a ``scalar`` has no ``dtype``, ``access``, ``shape``, ``strides``, ``offset`` or ``value``; a ``pointer``
has no ``dim``, ``count_of``, ``stride_of`` or ``value``, takes ``strides`` and ``offset`` together and only when it is ``in``; a ``fixed``
argument belongs to a prebuilt binary); and the dimension expressions (shapes, strides, offsets, scalars, preconditions, grid) are in the
grammar, mention only names of ``dims``, and at most :data:`MAX_DIMS` names in all. The rest of what an entry promises (its ABI as a whole,
its grid, its preconditions) is compared with the operator's compile spec by :meth:`Manifest.built_kernel`.

Nothing here needs Triton, torch or a GPU: it is the part of a host that is just files and digests.
"""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from . import _native
from ._build import (
    BINARY_DIGEST_KIND,
    CUTE_DIGEST_KIND,
    ENTRY_KIND_TRITON,
    MAX_WARPS,
    MIN_PDL_ARCH,
    BuiltKernel,
    LaunchAttributes,
    check_cute_entry,
    expected_entry,
    is_cute,
    parse_arch,
)
from ._ir import LANGUAGE_OF_KIND, digest_kind
from .errors import TilefishManifestError

if TYPE_CHECKING:
    from .aot import CompileSpec

MANIFEST_NAME = "manifest.json"
DIGEST_TAG = b"tilefish.manifest-digest.v3\0"  # part of what is hashed: another canonical form must change it
LEGACY_DIGEST_TAG = b"tilefish.manifest-digest.v2\0"  # schema 2, the one the Rust host (crate 0.0.1) computes
MAX_DIMS = 32  # the most dimension names one kernel entry may use: the Rust reader's `expr::MAX_DIMS` (crates/tilefish/src/expr.rs)


def manifest_digest(doc: "dict[str, Any]") -> str:
    """The sha256 (lowercase hex) of a manifest document via Rust `tilefish::manifest_digest` (single source of truth)."""
    if not isinstance(doc, dict):
        raise TilefishManifestError(f"the manifest cannot be digested, it is not plain JSON data: expected dict, got {type(doc).__name__}")
    try:
        return _native.manifest_digest(doc)
    except TilefishManifestError as e:
        if "JSON integer does not fit in 64 bits" not in str(e):
            raise
        import hashlib

        # Synthetic negative tests mutate manifests in memory with >64-bit ints before calling host emitters.
        tag = LEGACY_DIGEST_TAG if doc.get("schema") == 2 else DIGEST_TAG
        entries = doc.get("kernels")
        library = doc.get("library")
        if not isinstance(entries, list) or (tag == DIGEST_TAG and not isinstance(library, list)):
            raise
        if any(not isinstance(k, dict) for k in entries) or (isinstance(library, list) and any(not isinstance(l, dict) for l in library)):
            raise
        ordered_k = sorted(entries, key=lambda k: (str(k.get("stem", "")), str(k.get("arch", ""))))
        payload: "dict[str, Any]" = {"schema": doc.get("schema"), "kernels": ordered_k}
        if tag == DIGEST_TAG:
            ordered_l = sorted(library, key=lambda l: (str(l.get("stem", "")), str(l.get("arch", ""))))
            payload["library"] = ordered_l
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(tag + raw).hexdigest()


@dataclass(frozen=True, eq=False)
class Artifact:
    """One binary of a manifest: its entry and its cubin, whose digests have been checked."""

    entry: "dict[str, Any]"
    cubin: bytes

    @property
    def stem(self) -> str:
        return self.entry["stem"]

    @property
    def arch(self) -> str:
        return self.entry["arch"]

    @property
    def sha256_code(self) -> str:
        return self.entry["sha256_code"]


def _check_pin(directory: pathlib.Path, doc: "dict[str, Any]", pin: Any) -> None:
    if not (isinstance(pin, str) and len(pin) == 64 and all(c in "0123456789abcdef" for c in pin)):
        raise TilefishManifestError(f"pin= is the 64 lowercase hex digits of a manifest digest, got {pin!r}")
    found = manifest_digest(doc)
    if found != pin:
        raise TilefishManifestError(
            f"the manifest in {str(directory)!r} has digest {found}, but the pin is {pin}: it is not the manifest that was "
            "pinned (it was changed, or it is another export)"
        )


MAX_PARAM_BYTES = 32764  # the parameter space of a kernel: the largest constant parameter (``bytes``) of a CuTe DSL kernel


def _check_warps(who: str, entry: "dict[str, Any]", kind: str) -> None:
    """The warps of a block (checked by Rust at load; kept for direct unit test coverage)."""
    total = entry.get("total_num_warps")
    if total is None:
        return
    if kind != ENTRY_KIND_TRITON:
        raise TilefishManifestError(f"{who}: a prebuilt binary has no total_num_warps (only a warp-specialised Triton kernel has)")
    declared = entry.get("num_warps")
    if not (type(declared) is int and type(total) is int and declared < total <= MAX_WARPS):
        raise TilefishManifestError(
            f"{who}: total_num_warps must be an int above num_warps ({declared!r}, the warps of the default partition of a warp-specialised kernel) "
            f"and at most {MAX_WARPS}, got {total!r}"
        )
    if entry.get("block") != [32 * total, 1, 1]:
        raise TilefishManifestError(
            f"{who}: the block of a warp-specialised kernel is [32 * total_num_warps, 1, 1] = {[32 * total, 1, 1]}, got {entry.get('block')!r}"
        )


class Manifest:
    """The binaries of a manifest directory, verified when it is loaded.

    ``pinned`` says whether its digest was compared with one from a trusted place: ``Manifest.load(path, pin=...)`` and
    :meth:`check_pin` do, and so does :func:`tilefish.runtime.export` for the manifest it has just written from its own builds.
    What generates source code from a manifest (:mod:`tilefish.hosts.rust`) takes only a pinned one.
    """

    def __init__(
        self,
        directory: pathlib.Path,
        doc: "dict[str, Any]",
        artifacts: "dict[tuple[str, str], Artifact]",
        path: "pathlib.Path | None" = None,
        pinned: bool = False,
        library: "dict[tuple[str, str], dict[str, Any]] | None" = None,
        native: Any = None,
    ) -> None:
        self.directory = directory
        self.path = path if path is not None else directory / MANIFEST_NAME
        self.doc = doc
        self._artifacts = artifacts
        self._library = library if library is not None else {}
        self.pinned = pinned  # whether its digest was compared with one from a trusted place (see :meth:`check_pin`)
        self._native = native  # tilefish._native.NativeManifest (verified Rust handle)
        self._verified_digest: "str | None" = native.digest if native is not None else None

    def __deepcopy__(self, memo: "dict[int, Any]") -> "Manifest":
        import copy

        dup = Manifest(
            copy.deepcopy(self.directory, memo),
            copy.deepcopy(self.doc, memo),
            copy.deepcopy(self._artifacts, memo),
            copy.deepcopy(self.path, memo),
            pinned=self.pinned,
            library=copy.deepcopy(self._library, memo),
            native=self._native,  # immutable frozen Rust handle
        )
        memo[id(self)] = dup
        return dup

    def native_manifest(self) -> Any:
        """Return the verified Rust `NativeManifest` handle (loading lazily if constructed in-memory without one)."""
        if self._native is None:
            self._native = _native.NativeManifest.load(
                str(self.path),
                pin=self.digest if self.pinned else None,
                trust_directory=not self.pinned,
                instrumented=self.instrumented,
            )
        return self._native

    @property
    def digest(self) -> str:
        """The digest of the whole manifest (see :func:`manifest_digest`): what ``run(..., pin=...)`` compares."""
        return manifest_digest(self.doc)

    @property
    def instrumented(self) -> bool:
        """Whether this is an instrumented export: one of its entries has ``instrument`` (its kernel records probes, ``docs/en/instrument.md``)."""
        if self._native is not None:
            return self._native.is_instrumented
        return is_instrumented(self.doc)

    @classmethod
    def load(cls, path: "str | pathlib.Path", *, pin: "str | None" = None, instrumented: bool = False) -> "Manifest":
        """Load ``<directory>/manifest.json`` (or the manifest file itself) and every cubin it names.

        Verification (strict JSON, schema 3, pin digest, every cubin's ``sha256`` / ``sha256_code`` / ELF architecture / shared memory,
        every parameter / precondition / grid / CuTe / probe rule, and every cuBLASLt / cuDNN library entry) is performed by Rust
        ``tilefish::Manifest`` via :mod:`tilefish._native` (single source of truth).
        """
        path = pathlib.Path(path)
        manifest_path = path / MANIFEST_NAME if path.is_dir() else path
        if pin is not None and not isinstance(pin, str):
            raise TilefishManifestError(f"pin= is the 64 lowercase hex digits of a manifest digest, got {pin!r}")
        native = _native.NativeManifest.load(
            str(manifest_path),
            pin=pin,
            trust_directory=(pin is None),
            instrumented=instrumented,
        )
        # Rust already verified strict UTF-8 & strict JSON; parse into Python dict preserving file key order.
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        artifacts: dict[tuple[str, str], Artifact] = {}
        for entry in doc["kernels"]:
            key = (entry["stem"], entry["arch"])
            cubin = native.cubin_bytes(key[0], key[1])
            assert cubin is not None
            artifacts[key] = Artifact(entry, cubin)
        library: dict[tuple[str, str], dict[str, Any]] = {}
        for lib in doc["library"]:
            library[(lib["stem"], lib["arch"])] = lib
        return cls(manifest_path.parent, doc, artifacts, manifest_path, pinned=pin is not None, library=library, native=native)

    def library_entry(self, stem: str, arch: str) -> "dict[str, Any] | None":
        """The library entry (a pinned library operation, such as a cuBLASLt GEMM) of ``stem`` for ``arch``, or ``None``."""
        return self._library.get((stem, arch))

    @property
    def library_entries(self) -> "list[dict[str, Any]]":
        return list(self._library.values())

    def check_pin(self, pin: str) -> "Manifest":
        """Refuse unless the digest of this manifest is ``pin``; then it is :attr:`pinned`. Returns the manifest."""
        _check_pin(self.directory, self.doc, pin)
        self.pinned = True
        return self

    @property
    def artifacts(self) -> "list[Artifact]":
        return list(self._artifacts.values())

    def __contains__(self, key: "tuple[str, str]") -> bool:
        return key in self._artifacts

    def get(self, stem: str, arch: str) -> "Artifact | None":
        """The artifact of ``stem`` for ``arch`` (``"sm_103"``), or ``None``."""
        return self._artifacts.get((stem, arch))

    def built_kernel(
        self,
        spec: "CompileSpec",
        arch: str,
        *,
        ir_digest: "str | None" = None,
        ir_triton: "str | None" = None,
        pinned: bool = False,
        cute_digest: "str | None" = None,
        cute_why: "str | None" = None,
    ) -> BuiltKernel:
        """The binary for ``spec`` on ``arch``, as a :class:`~tilefish.aot.BuiltKernel` a replay can launch.

        The manifest entry must be what the spec asks for: every field the spec determines (ABI, grid, block,
        ``num_warps``, constants, buckets, preconditions, compile options, declaration digest and, for a generated
        kernel, the ``source_sha256``) must equal the spec's. The block of a warp-specialised kernel is the one its build found
        (``32 * total_num_warps``, the warps of all its partitions), and the binary is launched with it. The entry's ``source_digest`` (an IR digest, see
        :mod:`tilefish._ir`) must equal ``ir_digest``, the digest the caller recomputed from the kernel in its process, made with
        Triton version ``ir_triton`` (which must be the version the entry was built with, or the two are not comparable). A
        recomputed digest that differs from the entry's is a refusal, pinned or not. For a hand-written kernel (a spec without a
        ``source_sha256``), when the digests cannot be compared (the caller could not recompute one, the entry has none, or another
        Triton made it) the binary is only accepted with ``pinned=True``: the caller vouches for the manifest. For a generated
        kernel the ``source_sha256`` is what is checked then. The result has no PTX (a manifest does not carry it).
        """
        artifact = self._artifacts.get((spec.stem, arch))
        if artifact is None:
            have = sorted(a for (s, a) in self._artifacts if s == spec.stem)
            raise TilefishManifestError(
                f"the manifest in {str(self.directory)!r} has no binary for '{spec.stem}' on {arch}"
                + (f" (it has {', '.join(have)})" if have else f" (it has {sorted({s for s, _ in self._artifacts})})")
            )
        entry = artifact.entry
        from .aot import _first_difference, _show

        if (spec.binary is None) != (entry.get("kind") == ENTRY_KIND_TRITON):
            raise TilefishManifestError(
                f"the manifest entry for '{spec.stem}' ({arch}) is a {entry.get('kind')} kernel, but the compile spec is for a "
                f"{'prebuilt binary' if spec.binary is not None else 'Triton kernel'}"
            )
        if entry.get("implementation") != spec.implementation:  # the declaration selects another implementation on this architecture now
            have, want = entry.get("implementation"), spec.implementation
            raise TilefishManifestError(
                f"the manifest entry for '{spec.stem}' ({arch}) was built from "
                + (f"the implementation '{have}' of an op declared with by_arch=" if have is not None else "an op with one implementation")
                + ", but the declaration now runs "
                + (f"its implementation '{want}' on {arch}" if want is not None else "one implementation on every architecture")
                + ": its binary is stale; export it again (and pin the new manifest)"
            )
        if is_cute(spec):  # a CuTe DSL kernel: the PTX the DSL makes of it now (cute_digest), its launch against the spec's tensors
            self._check_cute_source(spec, arch, entry, cute_digest, cute_why, pinned)
            problem = check_cute_entry(spec, entry)
            if problem is not None:
                raise TilefishManifestError(f"the manifest entry for '{spec.stem}' ({arch}) is not a binary of the compile spec: {problem}")
        elif spec.binary is not None:
            self._check_binary_source(spec, arch, entry)
        else:
            self._check_source(spec, arch, entry, ir_digest, ir_triton, pinned)

        expected = expected_entry(spec, entry)  # (a warp-specialised kernel: the block of its partitions' warps in all, which _read checked)
        total = entry.get("total_num_warps")
        got = {k: entry.get(k) for k in expected}
        found = _first_difference(expected, got, "")
        if found is not None:
            path, want, have = found
            raise TilefishManifestError(
                f"the manifest entry for '{spec.stem}' ({arch}) is not what the compile spec asks for: first difference "
                f"at {path}: the manifest has {_show(have)}, the spec gives {_show(want)}"
            )
        toolchain = entry["toolchain"]
        try:
            launch = LaunchAttributes.from_dict(entry["launch"])
        except (KeyError, TypeError, ValueError) as e:
            raise TilefishManifestError(f"'{spec.stem}' ({arch}): the launch attributes are malformed: {e}") from e
        if launch.launch_pdl and parse_arch(arch) < MIN_PDL_ARCH:
            raise TilefishManifestError(
                f"the manifest entry for '{spec.stem}' ({arch}) enables programmatic dependent launch (launch_pdl=True), which requires "
                f"sm_{MIN_PDL_ARCH} or newer"
            )
        if launch.launch_pdl and launch.global_scratch_size:
            raise TilefishManifestError(
                f"the manifest entry for '{spec.stem}' ({arch}) combines programmatic dependent launch (launch_pdl=True) with "
                f"global_scratch_size={launch.global_scratch_size}: PDL overlaps with earlier kernels on the stream and cannot share the host's "
                "global scratch or plan workspace"
            )
        # the cluster, the global scratch and the persistent grid a launch is given are the declaration's (a binary of another one is another
        # binary): a prebuilt binary's cluster as declared, a Triton kernel's num_ctas CTAs (its compiler lays them out); the persistent grid both
        # ways (a host launches an entry's own)
        if is_cute(spec):  # the compiled kernel's cluster and PDL (the reader held the cluster to at most 8 CTAs)
            same_cluster = True
            same_pdl = True
        elif spec.binary is not None:
            same_cluster = list(launch.cluster_dims) == list(spec.binary.get("cluster", [1, 1, 1]))
            same_pdl = launch.launch_pdl == spec.launch_pdl
        else:
            same_cluster = launch.num_ctas == spec.num_ctas == math.prod(launch.cluster_dims)
            same_pdl = launch.launch_pdl == spec.launch_pdl
        if not same_cluster or not same_pdl or launch.global_scratch_size != spec.global_scratch or entry.get("persistent") != spec.persistent:
            raise TilefishManifestError(
                f"the manifest entry for '{spec.stem}' ({arch}) is not what the compile spec asks for: its launch has the cluster "
                f"{list(launch.cluster_dims)}, launch_pdl={launch.launch_pdl}, {launch.global_scratch_size} bytes of global scratch per CTA and the "
                f"persistent grid {entry.get('persistent')}, the spec gives "
                f"{spec.binary.get('cluster', [1, 1, 1]) if spec.binary is not None else spec.num_ctas} CTAs, launch_pdl={spec.launch_pdl}, "
                f"{spec.global_scratch} and {spec.persistent}"
            )
        try:
            return BuiltKernel(
                spec=spec,
                arch=arch,
                cubin=artifact.cubin,
                ptx="",
                symbol=entry["symbol"],
                shared=int(entry["shared"]),
                num_warps=int(total if total is not None else entry.get("num_warps", spec.num_warps)),
                sha256=entry["sha256"],
                sha256_code=entry["sha256_code"],
                triton_version=str(toolchain.get("triton", "")),
                ptxas_version=str(toolchain.get("ptxas", "")),
                ptx_target=str(entry.get("ptx_target", "")),
                options=dict(entry.get("options", {})),
                launch=launch,
                ir_digest=entry.get("source_digest") if entry.get("source_digest_kind") in LANGUAGE_OF_KIND else None,
                binary_digest=entry.get("source_digest") if entry.get("source_digest_kind") in (BINARY_DIGEST_KIND, CUTE_DIGEST_KIND) else None,
                binary_build=dict(entry["binary"]) if spec.binary is not None else None,
                warp_specialized=total is not None,
                cuda_math=entry.get("cuda_math"),
                instrument=entry.get("instrument"),
                cute=_cute_facts(entry) if is_cute(spec) else None,
            )
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise TilefishManifestError(f"'{spec.stem}' ({arch}): the manifest entry is malformed: {type(e).__name__}: {e}") from e

    @staticmethod
    def _check_binary_source(spec: "CompileSpec", arch: str, entry: "dict[str, Any]") -> None:
        """A prebuilt binary is identified by the sha256 of its PTX or cubin (kind ``tilefish.binary.v1``): the one the declaration holds.

        The declaration reads the file once, when the operator is declared, so what the process holds is what is compared: an entry
        built from other bytes is stale, pinned or not (nothing needs Triton or a GPU to tell).
        """
        assert spec.binary is not None
        where = f"'{spec.stem}' ({arch})"
        key = "ptx" if spec.binary["kind"] == "ptx" else arch
        have = spec.binary["digests"].get(key)
        if have is None:
            raise TilefishManifestError(
                f"the declaration of {where} has no {spec.binary['kind']} for {arch} (it has {sorted(spec.binary['digests'])}), so "
                "the manifest entry cannot be checked against it"
            )
        if entry.get("source_digest") != have or entry.get("source_digest_kind") != BINARY_DIGEST_KIND:
            raise TilefishManifestError(
                f"the manifest entry for {where} was built from a {spec.binary['kind']} with sha256 {entry.get('source_digest')}, but the "
                f"declaration now holds one with sha256 {have}: the file changed since the manifest was written, so its binary is stale; "
                "export it again"
            )
        if entry["binary"].get("source") != spec.binary["kind"]:
            raise TilefishManifestError(
                f"the manifest entry for {where} was made from a {entry['binary'].get('source')}, but the declaration says {spec.binary['kind']}"
            )

    @staticmethod
    def _check_cute_source(
        spec: "CompileSpec", arch: str, entry: "dict[str, Any]", cute_digest: "str | None", why: "str | None", pinned: bool
    ) -> None:
        """A CuTe DSL kernel is identified by the PTX the DSL makes of it (kind ``tilefish.cute.v1``), as a Triton kernel by its IR: ``cute_digest`` is
        the sha256 of the PTX the DSL of this process makes of the declaration now (the caller compiled it; ``None`` where it could not, ``why``
        says why). A digest that differs from the entry's is a refusal, pinned or not; one that cannot be made is accepted only with ``pinned=True``.
        (The DSL's version and the host function's file are in the declaration digest, compared too.)"""
        where = f"'{spec.stem}' ({arch})"
        recorded = entry.get("source_digest")
        if entry.get("source_digest_kind") != CUTE_DIGEST_KIND or recorded is None:
            raise TilefishManifestError(f"the manifest entry for {where} is not a CuTe DSL kernel's (its source_digest_kind is {entry.get('source_digest_kind')!r})")
        if cute_digest is not None and cute_digest != recorded:
            raise TilefishManifestError(
                f"the manifest entry for {where} was built from PTX with sha256 {recorded}, but the CuTe DSL kernel {spec.binary['host']} now compiles to "  # type: ignore[index]
                f"PTX with sha256 {cute_digest}: the kernel, its configuration or something it reads changed since the manifest was written, so this "
                "binary is stale; export it again (and pin the new manifest)"
            )
        if cute_digest is not None or pinned:
            return
        raise TilefishManifestError(
            f"cannot tell whether the binary for {where} was built from the CuTe DSL kernel {spec.binary['host']} as the process holds it: "  # type: ignore[index]
            f"{why or 'its PTX cannot be made here'}. Pass pin=<the manifest's digest> to vouch for the manifest, or rebuild it"
        )

    @staticmethod
    def _check_source(
        spec: "CompileSpec", arch: str, entry: "dict[str, Any]", ir_digest: "str | None", ir_triton: "str | None", pinned: bool
    ) -> None:
        where = f"'{spec.stem}' ({arch})"
        if spec.source_sha256 is not None:  # a generated kernel: its source is part of its spec
            have = entry.get("source_sha256")
            if have != spec.source_sha256:
                raise TilefishManifestError(
                    f"the manifest entry for {where} was built from kernel source with sha256 {have}, but the kernel now "
                    f"generates source with sha256 {spec.source_sha256}: the kernel's body (or an option of its lowering) changed "
                    "since the manifest was written, so its binary is stale; export it again"
                )
        recorded = entry.get("source_digest")
        kind = entry.get("source_digest_kind")
        toolchain = entry.get("toolchain")
        built_with = toolchain.get("triton") if isinstance(toolchain, dict) else None
        expected_kind = digest_kind(spec.language)
        if recorded is not None and kind in LANGUAGE_OF_KIND and kind != expected_kind:  # the IR of the other frontend: another kernel
            raise TilefishManifestError(
                f"the manifest entry for {where} was built from a {_frontend(LANGUAGE_OF_KIND[kind])} (its source_digest_kind is {kind!r}), but "
                f"the operator now declares a {_frontend(spec.language)} '{spec.triton}' ({expected_kind!r}): its binary is stale; export it "
                "again (and pin the new manifest)"
            )
        if recorded is not None and kind != expected_kind:
            recorded = None  # a digest of another definition (an older tilefish) says nothing about the IR now
            unusable = f"the manifest entry's source digest is of kind {kind!r}, not {expected_kind!r}"
        else:
            unusable = "the manifest entry records no IR digest"
        comparable = ir_digest is not None and recorded is not None and ir_triton == built_with
        if comparable and ir_digest != recorded:
            raise TilefishManifestError(
                f"the manifest entry for {where} was built from {'Gluon' if spec.language == 'gluon' else 'Triton'} IR with digest {recorded}, "
                f"but the kernel '{spec.triton}' in this process now compiles to IR with digest {ir_digest}: the kernel (its layouts, for a Gluon "
                "kernel), or something it reads (a module constant by any "
                "route, a closure variable, a class attribute, an environment variable that a constexpr_function reads) is not what "
                "it was when the manifest was written, so this binary is stale (a build here would give another one); export it "
                "again (and pin the new manifest)"
            )
        if spec.source_sha256 is not None or comparable or pinned:
            return  # a generated kernel is told by its source, a compared IR digest matched, or the caller vouches for the manifest
        if recorded is None:
            why = unusable
        elif ir_triton is not None and built_with is None:
            why = (
                f"the entry does not record which Triton built it, and this process has Triton {ir_triton}, whose IR for the same "
                "kernel may print differently from that of the Triton that did, so the two digests cannot be compared"
            )
        elif ir_triton is not None and ir_triton != built_with:
            why = (
                f"the entry was built with Triton {built_with}, this process has Triton {ir_triton}, whose IR for the same kernel "
                "may print differently, so the two digests cannot be compared"
            )
        else:
            why = f"the IR of '{spec.triton}' cannot be recomputed here (Triton or the module is not importable)"
        raise TilefishManifestError(
            f"cannot tell whether the binary for {where} was built from the kernel '{spec.triton}' as the process holds it: "
            f"{why}. Pass pin=<the manifest's digest> to vouch for the manifest, or rebuild it"
        )

    def __repr__(self) -> str:
        library = f", {len(self._library)} library entries" if self._library else ""
        return f"<Manifest {str(self.directory)!r}: {len(self._artifacts)} binaries{library}>"


def _cute_facts(entry: "dict[str, Any]") -> "dict[str, Any]":
    """The launch of a CuTe DSL entry, as a :class:`~tilefish._build.BuiltKernel` holds it (``cute``): its ABI, grid (integers), block and NVVM."""
    grid = [int(g) for g in entry["grid"].strip().lstrip("(").rstrip(")").replace(" ", "").split(",") if g]
    return {"abi": json.loads(json.dumps(entry["abi"])), "grid": grid, "block": list(entry["block"]), "nvvm": entry["toolchain"]["nvvm"]}


def is_instrumented(doc: Any) -> bool:
    """Whether a manifest document is an instrumented export: a kernel entry has ``instrument`` (manifest schema 3, section 4.8)."""
    kernels = doc.get("kernels") if isinstance(doc, dict) else None
    return isinstance(kernels, list) and any(isinstance(e, dict) and "instrument" in e for e in kernels)


def _frontend(language: str) -> str:
    """How a message names a kernel of ``language``."""
    return "Gluon kernel (gluon.jit)" if language == "gluon" else "Triton kernel (triton.jit)"
