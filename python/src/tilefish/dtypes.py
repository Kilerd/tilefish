"""Element types and block-scaled quantized formats."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

from .errors import TilefishDeclarationError, TilefishTypeError

if TYPE_CHECKING:
    from .dims import DimExpr


@dataclass(frozen=True)
class DType:
    """A scalar element type.

    ``triton_ptr`` is the spelling of a pointer to this type in a Triton
    signature, ``triton_scalar`` the spelling of a by-value scalar (``None``
    when Triton has no scalar of this type). ``bits`` is the width of one
    element; sub-byte types (``e2m1``) are stored packed, ``elems_per_byte``
    elements to a byte, and their pointer type is the pointer to the storage
    byte (``*u8``).
    """

    name: str
    bits: int
    kind: str  # "float" | "int" | "uint" | "bool"
    triton_ptr: str
    triton_scalar: str | None = None
    exp_bits: int = 0  # floats only
    man_bits: int = 0  # floats only (explicit mantissa bits)
    signed: bool = True
    computable: bool = True  # arithmetic is allowed; storage formats must be cast first

    @property
    def is_float(self) -> bool:
        return self.kind == "float"

    @property
    def is_int(self) -> bool:
        return self.kind in ("int", "uint")

    @property
    def is_bool(self) -> bool:
        """Whether this is :data:`bool_`, the type of a mask (what a comparison gives) inside a kernel body."""
        return self.kind == "bool"

    @property
    def elems_per_byte(self) -> int:
        return 8 // self.bits if self.bits < 8 else 1

    @property
    def storage_bits(self) -> int:
        return max(self.bits, 8)

    def int_range(self) -> tuple[int, int]:
        if not self.is_int:
            raise TilefishTypeError(f"{self.name} is not an integer type")
        if self.signed:
            return -(1 << (self.bits - 1)), (1 << (self.bits - 1)) - 1
        return 0, (1 << self.bits) - 1

    def can_represent(self, src: "DType") -> bool:
        """True when every value of ``src`` is exactly representable in ``self``."""
        if src == self:
            return True
        if src.is_bool:  # a mask is 0 or 1, which every type represents
            return True
        if self.is_bool:  # a mask comes from a comparison (x != 0), never from a cast
            return False
        if self.is_float:
            if src.is_float:
                return (
                    (self.signed or not src.signed)
                    and self.exp_bits >= src.exp_bits
                    and self.man_bits >= src.man_bits
                )
            magnitude_bits = src.bits - (1 if src.signed else 0)
            return (self.signed or not src.signed) and magnitude_bits <= self.man_bits + 1
        # integer destination
        if src.is_float:
            return False
        if src.signed == self.signed:
            return self.bits >= src.bits
        if not src.signed and self.signed:
            return self.bits > src.bits
        return False

    def is_narrowing_to(self, dst: "DType") -> bool:
        """True when casting ``self`` -> ``dst`` can round, saturate or truncate."""
        return dst != self and not dst.can_represent(self)

    def __getitem__(self, item: Any) -> Any:
        """``i64[n]``: the annotation of an extern's runtime scalar parameter that carries the dimension expression ``n`` as an ``i64`` (see
        :class:`tilefish.types.DimScalarType`); ``i32[n]`` is ``n``. Any other dtype is refused."""
        from .types import dim_scalar

        return dim_scalar(self, item)

    def __reduce__(self) -> Any:
        fields = (
            self.name, self.bits, self.kind, self.triton_ptr, self.triton_scalar,
            self.exp_bits, self.man_bits, self.signed, self.computable,
        )  # fmt: skip
        return (_rebuild_dtype, fields)

    def __repr__(self) -> str:
        return self.name

    __str__ = __repr__


def _rebuild_dtype(*fields: Any) -> DType:
    """Unpickling and deep copies of a built-in dtype give back the dtype object itself."""
    built = DType(*fields)
    canonical = ALL_DTYPES.get(built.name, bool_ if built.name == "bool" else None)
    return canonical if canonical == built else built


bf16 = DType("bf16", 16, "float", "*bf16", "bf16", exp_bits=8, man_bits=7)
f16 = DType("f16", 16, "float", "*fp16", "fp16", exp_bits=5, man_bits=10)
f32 = DType("f32", 32, "float", "*fp32", "fp32", exp_bits=8, man_bits=23)
i32 = DType("i32", 32, "int", "*i32", "i32")
i64 = DType("i64", 64, "int", "*i64", "i64")
u8 = DType("u8", 8, "uint", "*u8", "u8", signed=False)
e4m3 = DType("e4m3", 8, "float", "*fp8e4nv", "fp8e4nv", exp_bits=4, man_bits=3, computable=False)
e5m2 = DType("e5m2", 8, "float", "*fp8e5", "fp8e5", exp_bits=5, man_bits=2, computable=False)
# 4-bit float, two elements packed per byte; Triton sees the storage bytes.
e2m1 = DType("e2m1", 4, "float", "*u8", None, exp_bits=2, man_bits=1, computable=False)
# 8-bit unsigned power-of-two scale (exponent only).
ue8m0 = DType("ue8m0", 8, "float", "*u8", None, exp_bits=8, man_bits=0, signed=False, computable=False)

# The type of a mask: what a comparison (==, !=, <, <=, >, >=) gives, what &, |, ^ and ~ combine and what tilefish.where selects
# with. It is a value inside a kernel body only. It has no arithmetic, and it is not a storage type: no parameter, result or manifest
# entry has it (so it is not in ALL_DTYPES). A mask is stored as a number with .to(u8) (0 or 1) and read back with a comparison
# (m != 0). Triton's int1.
bool_ = DType("bool", 8, "bool", "*i1", "i1", signed=False, computable=False)

ALL_DTYPES: Mapping[str, DType] = {
    d.name: d for d in (bf16, f16, f32, i32, i64, u8, e4m3, e5m2, e2m1, ue8m0)
}


SCALE_LAYOUTS = ("row_major", "cublaslt_128x4")


@dataclass(frozen=True, repr=False)
class BlockScaled:
    """A block-scaled quantized format, usable as a tensor dtype.

    ``block`` consecutive elements along ``axis`` share one ``scale`` value;
    ``global_scale`` (optional) is the dtype of one extra per-tensor scale;
    ``scale_layout`` specifies the physical memory layout of the scale tensor
    (``"row_major"`` or NVIDIA cuBLASLt's ``"cublaslt_128x4"`` swizzled tile layout).
    """

    elem: DType
    scale: DType
    block: int
    axis: int = -1
    global_scale: DType | None = None
    scale_layout: str = "row_major"

    def __post_init__(self) -> None:
        if not isinstance(self.elem, DType):
            raise TilefishDeclarationError(f"BlockScaled: elem must be a DType, got {self.elem!r}")
        if not isinstance(self.scale, DType):
            raise TilefishDeclarationError(f"BlockScaled: scale must be a DType, got {self.scale!r}")
        if self.global_scale is not None and not isinstance(self.global_scale, DType):
            raise TilefishDeclarationError(
                f"BlockScaled: global_scale must be a DType or None, got {self.global_scale!r}"
            )
        if isinstance(self.block, bool) or not isinstance(self.block, int) or self.block < 1:
            raise TilefishDeclarationError(f"BlockScaled: block must be a positive int, got {self.block!r}")
        if isinstance(self.axis, bool) or not isinstance(self.axis, int):
            raise TilefishDeclarationError(f"BlockScaled: axis must be an int, got {self.axis!r}")
        if self.block % self.elem.elems_per_byte:
            raise TilefishDeclarationError(
                f"BlockScaled: block {self.block} must be a multiple of "
                f"{self.elem.elems_per_byte} (elements packed per byte of {self.elem})"
            )
        if self.scale_layout not in SCALE_LAYOUTS:
            raise TilefishDeclarationError(
                f"BlockScaled: scale_layout must be one of {SCALE_LAYOUTS}, got {self.scale_layout!r}"
            )

    def with_layout(self, scale_layout: str) -> "BlockScaled":
        """Return the same format with a specific physical ``scale_layout`` contract."""
        if scale_layout == self.scale_layout:
            return self
        return BlockScaled(self.elem, self.scale, self.block, self.axis, self.global_scale, scale_layout)

    def normalized(self, rank: int) -> "BlockScaled":
        """Return the same format with ``axis`` made non-negative for a tensor of ``rank``."""
        axis = self.normalized_axis(rank)
        if axis == self.axis:
            return self
        return BlockScaled(self.elem, self.scale, self.block, axis, self.global_scale, self.scale_layout)

    def normalized_axis(self, rank: int) -> int:
        if not -rank <= self.axis < rank:
            raise TilefishTypeError(
                f"{self!r}: axis {self.axis} is out of range for a rank-{rank} tensor"
            )
        return self.axis % rank

    def check_shape(self, shape: "tuple[DimExpr, ...]", known: "Mapping[DimExpr, int] | None" = None) -> None:
        """Raise unless the blocked axis of ``shape`` is provably divisible by ``block``."""
        axis = self.normalized_axis(len(shape))
        dim = shape[axis]
        if not dim.is_divisible_by(self.block, known):
            hint = (
                f"static size {dim.value} is not a multiple of {self.block}"
                if dim.is_static
                else f"declare it with Dim(..., divisible_by={self.block})"
            )
            raise TilefishTypeError(
                f"{self!r}: blocked axis {axis} has size {dim}, which is not divisible by "
                f"block={self.block} ({hint})"
            )

    def scale_shape(self, shape: "tuple[DimExpr, ...]", known: "Mapping[DimExpr, int] | None" = None) -> "tuple[DimExpr, ...]":
        """Logical shape of the scale tensor: the blocked axis divided by ``block``."""
        from .dims import cdiv

        self.check_shape(shape, known)
        axis = self.normalized_axis(len(shape))
        out = list(shape)
        out[axis] = cdiv(shape[axis], self.block)  # exact: divisibility was just checked
        return tuple(out)

    @property
    def data_storage_dtype(self) -> DType:
        """Physical storage dtype of the packed element buffer (``u8`` for sub-byte ``e2m1``, else ``elem``)."""
        return u8 if self.elem.bits < 8 else self.elem

    @property
    def scale_storage_dtype(self) -> DType:
        """Physical storage dtype of the scale buffer (``u8`` for ``ue8m0``, else ``scale``)."""
        return u8 if self.scale == ue8m0 else self.scale

    def data_storage_shape(self, shape: "tuple[int, ...]") -> "tuple[int, ...]":
        """Concrete storage byte-element shape of the packed data buffer for a concrete logical ``shape``."""
        axis = self.normalized_axis(len(shape))
        if shape[axis] % self.block != 0:
            raise TilefishTypeError(f"{self!r}: axis {axis} size {shape[axis]} is not divisible by block={self.block}")
        out = list(shape)
        out[axis] = shape[axis] // self.elem.elems_per_byte
        return tuple(out)

    def scale_storage_shape(self, shape: "tuple[int, ...]") -> "tuple[int, ...]":
        """Concrete physical storage shape of the scale buffer (linear or padded ``cublaslt_128x4``)."""
        axis = self.normalized_axis(len(shape))
        if shape[axis] % self.block != 0:
            raise TilefishTypeError(f"{self!r}: axis {axis} size {shape[axis]} is not divisible by block={self.block}")
        logical = list(shape)
        logical[axis] = shape[axis] // self.block
        if self.scale_layout == "row_major":
            return tuple(logical)
        # cublaslt_128x4 requires 2-D (or flattened leading rows x k_blocks) padded to multiples of (128, 4).
        if len(logical) < 2 or axis != len(logical) - 1:
            raise TilefishTypeError(
                f"{self!r}: scale_layout='cublaslt_128x4' requires rank >= 2 with blocked last axis, got shape {shape}"
            )
        rows = 1
        for d in logical[:-1]:
            rows *= d
        k_blocks = logical[-1]
        padded_rows = ((rows + 127) // 128) * 128
        padded_cols = ((k_blocks + 3) // 4) * 4
        return (padded_rows, padded_cols)

    def data_storage_shape_expr(
        self, shape: "tuple[DimExpr, ...]", known: "Mapping[DimExpr, int] | None" = None
    ) -> "tuple[DimExpr, ...]":
        """Symbolic physical storage shape of the packed data buffer."""
        from .dims import cdiv

        self.check_shape(shape, known)
        axis = self.normalized_axis(len(shape))
        out = list(shape)
        if self.elem.elems_per_byte > 1:
            out[axis] = cdiv(shape[axis], self.elem.elems_per_byte)
        return tuple(out)

    def scale_storage_shape_expr(
        self, shape: "tuple[DimExpr, ...]", known: "Mapping[DimExpr, int] | None" = None
    ) -> "tuple[DimExpr, ...]":
        """Symbolic physical storage shape of the scale buffer (linear or padded ``cublaslt_128x4``)."""
        from .dims import DimExpr, cdiv, products

        logical = self.scale_shape(shape, known)
        if self.scale_layout == "row_major":
            return logical
        axis = self.normalized_axis(len(shape))
        if len(logical) < 2 or axis != len(logical) - 1:
            raise TilefishTypeError(
                f"{self!r}: scale_layout='cublaslt_128x4' requires rank >= 2 with blocked last axis, got shape {shape}"
            )
        with products():
            rows: DimExpr = logical[0]
            for d in logical[1:-1]:
                rows = rows * d
        k_blocks = logical[-1]
        return (cdiv(rows, 128) * 128, cdiv(k_blocks, 4) * 4)

    def buffer_specs(
        self, name: str, shape: "tuple[DimExpr, ...]", known: "Mapping[DimExpr, int] | None" = None
    ) -> "tuple[tuple[str, DType, tuple[DimExpr, ...]], ...]":
        """Physical ``(buffer_name, storage_dtype, storage_shape)`` buffers implementing one block-scaled tensor.

        Matches Rust ``WeightArenaBuilder::push_block_scaled`` naming 1:1: ``name``, ``f"{name}__scale"``, and (when
        ``global_scale`` is set, e.g. :data:`NVFP4`) ``f"{name}__global_scale"`` of shape ``(1,)``.
        """
        from .dims import DimExpr

        specs: "list[tuple[str, DType, tuple[DimExpr, ...]]]" = [
            (name, self.data_storage_dtype, self.data_storage_shape_expr(shape, known)),
            (f"{name}__scale", self.scale_storage_dtype, self.scale_storage_shape_expr(shape, known)),
        ]
        if self.global_scale is not None:
            specs.append((f"{name}__global_scale", self.global_scale, (DimExpr.const(1),)))
        return tuple(specs)

    def __repr__(self) -> str:
        parts = f"elem={self.elem}, scale={self.scale}, block={self.block}, axis={self.axis}"
        if self.global_scale is not None:
            parts += f", global_scale={self.global_scale}"
        if self.scale_layout != "row_major":
            parts += f", scale_layout={self.scale_layout!r}"
        return f"BlockScaled({parts})"

    def __str__(self) -> str:
        """Compact form used when printing tensor types."""
        parts = f"{self.elem}, {self.scale}, {self.block}"
        if self.axis != -1:
            parts += f", axis={self.axis}"
        if self.global_scale is not None:
            parts += f", global_scale={self.global_scale}"
        if self.scale_layout != "row_major":
            parts += f", layout={self.scale_layout}"
        return f"blockscaled({parts})"


# Standard low-precision block-scaled formats (OCP MX and NVIDIA Blackwell NVFP4).
MXFP8 = BlockScaled(e4m3, ue8m0, 32)
MXFP4 = BlockScaled(e2m1, ue8m0, 32)
NVFP4 = BlockScaled(e2m1, e4m3, 16, global_scale=f32)
