"""Strict ELF64 section walk and cubin machine-code digest, backed by the Rust host (`crates/tilefish/src/elf.rs`).

Single source of truth: every call delegates to :mod:`tilefish._native` (`tilefish::elf`).
"""

from __future__ import annotations

from dataclasses import dataclass

from . import _native

CODE_DIGEST_FORMAT = 1  # bump when the canonical byte stream in crates/tilefish/src/elf.rs changes

SHT_NULL, SHT_SYMTAB, SHT_STRTAB, SHT_NOBITS, SHT_DYNSYM = 0, 2, 3, 8, 11
SHF_INFO_LINK = 0x40
SHN_XINDEX = 0xFFFF
EHDR_SIZE = 64
SHDR_SIZE = 64


def is_debug_section(name: str) -> bool:
    """Whether a section holds debug information: ``.debug_*``, ``.nv_debug_*`` or a wrapped variant of one."""
    return _native.elf_is_debug_section(name)


@dataclass(frozen=True)
class Section:
    index: int
    name: str
    type: int
    flags: int
    addr: int
    offset: int
    size: int
    link: int
    info: int
    addralign: int
    entsize: int


@dataclass(frozen=True)
class Elf:
    """The parts of an ELF64 file the digest needs: the identity fields, the sections and their contents."""

    ident: bytes
    type: int
    machine: int
    version: int
    flags: int
    sections: "tuple[Section, ...]"
    blob: bytes
    shstrndx: int = 0

    def data(self, section: Section) -> bytes:
        """The contents of a section (empty for a ``NOBITS`` section, which has none in the file)."""
        if section.type == SHT_NOBITS:
            return b""
        return self.blob[section.offset : section.offset + section.size]

    def section(self, name: str) -> "Section | None":
        return next((s for s in self.sections if s.name == name), None)


def parse_elf(blob: "bytes | bytearray | memoryview") -> Elf:
    """Walk the section header table of an ELF64 little-endian file via Rust `tilefish::elf::Elf::parse`."""
    raw = bytes(blob)
    ident, e_type, machine, version, flags, shstrndx, sections = _native.elf_parse(raw)
    return Elf(
        ident,
        e_type,
        machine,
        version,
        flags,
        tuple(Section(*s) for s in sections),
        raw,
        shstrndx,
    )


def sm_of(elf: Elf) -> "int | None":
    """The SM version a cubin is for (``103`` for sm_103), from its ELF header, or ``None``."""
    return _native.elf_sm(elf.blob)


def uses_shared(elf: Elf, symbol: str) -> bool:
    """Whether the kernel ``symbol`` uses shared memory: it has a ``.nv.shared.<symbol>`` section."""
    return _native.elf_uses_shared(elf.blob, symbol)


def shared_sizes(elf: Elf, symbol: str) -> "tuple[int, int]":
    """``(declared, reserved)``: the bytes of static shared memory ``symbol`` declares and the driver reserves."""
    return _native.elf_shared_sizes(elf.blob, symbol)


def code_digest(cubin: "bytes | bytearray | memoryview") -> str:
    """The sha256 (lowercase hex) of the machine code of a cubin via Rust `tilefish::elf::Elf::code_digest`."""
    return _native.elf_code_digest(bytes(cubin))
