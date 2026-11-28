//! Element types and the tensors a launch is given.
//!
//! A tensor of a launch is memory and a shape that must fit it. The memory is either a cudarc `CudaSlice` or view, borrowed
//! (`from_cuda`: no `unsafe`; making the tensor records nothing on the slice, and the launch gives the slice to cudarc's launch
//! builder on the launch stream, and makes the slice's own stream wait for the kernel: what that guarantees is in `memory`), or a
//! region of device memory that the host vouches for (a [`DevicePtr`]: an address, the bytes, the device, and a lifetime; `new`,
//! which needs `unsafe` to make the region, and nothing tracks it). [`TensorRef`] (read only) and [`TensorMut`] (written by the
//! kernel: `Out` and `InOut`) carry the element type in their type, so a generated launcher cannot be given a `bf16` tensor where
//! it wants `f32`. A tensor is a contiguous row-major tensor, or (`from_cuda_strided`, `new_strided`) a *view*: a shape, element strides and
//! the element offset of its first element from the start of its memory, for a parameter the manifest declares strided (`Strided[...]`
//! in Python); the view must fit its memory (its *extent*, one more than the largest element offset it reaches, from its first element on).
//! A tensor borrows what it is made of, for as long as it lives, and what it turns into for a launch ([`TensorArg`]) does too.

use std::borrow::Cow;
use std::marker::PhantomData;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};

use crate::error::{Error, Result};
use crate::manifest::Access;
use crate::memory::{CudaRead, CudaWrite, sealed};
use crate::region::DevicePtr;

/// An element type a binary can be given (the dtypes of Python's `TORCH_DTYPE_NAMES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// `bf16`, 2 bytes.
    Bf16,
    /// `f16`, 2 bytes.
    F16,
    /// `f32`, 4 bytes.
    F32,
    /// `i32`, 4 bytes.
    I32,
    /// `i64`, 8 bytes.
    I64,
    /// `u8`, 1 byte.
    U8,
    /// `e4m3` (Triton's `fp8e4nv`), 1 byte.
    E4m3,
    /// `e5m2` (Triton's `fp8e5`), 1 byte.
    E5m2,
}

impl DType {
    /// The name a manifest and a tilefish signature use (`"bf16"`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::E4m3 => "e4m3",
            Self::E5m2 => "e5m2",
        }
    }

    /// The dtype called `name` in a manifest, if it is one a binary can be run on.
    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Bf16, Self::F16, Self::F32, Self::I32, Self::I64, Self::U8, Self::E4m3, Self::E5m2]
            .into_iter()
            .find(|d| d.name() == name)
    }

    /// The bytes of one element.
    pub fn size(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::I64 => 8,
            Self::U8 | Self::E4m3 | Self::E5m2 => 1,
        }
    }

    /// How Triton spells a pointer to it (the `type` of a pointer parameter of a manifest).
    pub fn pointer_type(self) -> &'static str {
        match self {
            Self::Bf16 => "*bf16",
            Self::F16 => "*fp16",
            Self::F32 => "*fp32",
            Self::I32 => "*i32",
            Self::I64 => "*i64",
            Self::U8 => "*u8",
            Self::E4m3 => "*fp8e4nv",
            Self::E5m2 => "*fp8e5",
        }
    }

    /// Unified bit-level [`ScalarFormat`](crate::ScalarFormat) descriptor for this physical buffer dtype.
    pub const fn format(self) -> crate::quant::ScalarFormat {
        crate::quant::ScalarFormat::from_dtype(self)
    }
}

mod element_sealed {
    pub trait Sealed {}
}

/// The element type of a [`TensorRef`] or [`TensorMut`], as a type.
pub trait Element: element_sealed::Sealed + Copy + 'static {
    /// The runtime tag of the type.
    const DTYPE: DType;
}

macro_rules! elements {
    ($($(#[$doc:meta])* $name:ident => $tag:ident),* $(,)?) => {$(
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct $name;
        impl element_sealed::Sealed for $name {}
        impl Element for $name {
            const DTYPE: DType = DType::$tag;
        }
    )*};
}

elements! {
    /// Marker of `bf16` tensors.
    Bf16 => Bf16,
    /// Marker of `f16` tensors.
    F16 => F16,
    /// Marker of `f32` tensors.
    F32 => F32,
    /// Marker of `i32` tensors.
    I32 => I32,
    /// Marker of `i64` tensors.
    I64 => I64,
    /// Marker of `u8` tensors.
    U8 => U8,
    /// Marker of `e4m3` (`fp8e4nv`) tensors.
    E4m3 => E4m3,
    /// Marker of `e5m2` (`fp8e5`) tensors.
    E5m2 => E5m2,
}

/// How many elements a tensor reaches from its first one: the number of elements of a dense tensor, and for a view its *extent*, one more
/// than the largest element offset (`1 + sum((size - 1) * stride)`; 0 when a size is 0). Saturating: a number that does not fit is far
/// more than any memory has.
pub(crate) fn reach(shape: &[usize], strides: Option<&[usize]>) -> u128 {
    if shape.contains(&0) {
        return 0;
    }
    match strides {
        None => shape.iter().fold(1u128, |acc, d| acc.saturating_mul(*d as u128)),
        Some(strides) => shape
            .iter()
            .zip(strides)
            .fold(1u128, |acc, (n, s)| acc.saturating_add((*n as u128 - 1).saturating_mul(*s as u128))),
    }
}

/// The bytes from the start of the memory to the end of the last element a tensor reaches (`None` when they do not fit 64 bits).
fn bytes_of(shape: &[usize], strides: Option<&[usize]>, offset: usize, dtype: DType) -> Option<u64> {
    let elements = (offset as u128).checked_add(reach(shape, strides))?;
    u64::try_from(elements.checked_mul(dtype.size() as u128)?).ok()
}

/// The error of a tensor that needs more bytes than its memory has.
fn too_big(shape: &[usize], strides: Option<&[usize]>, offset: usize, dtype: DType, len_bytes: u64) -> Error {
    let needed = bytes_of(shape, strides, offset, dtype).map_or_else(|| "more than 2^64".to_owned(), |b| b.to_string());
    match strides {
        None => Error::Launch(format!(
            "a tensor of shape {shape:?} and dtype {} needs {needed} bytes, but its region has {len_bytes} bytes",
            dtype.name()
        )),
        Some(strides) => Error::Launch(format!(
            "a view of shape {shape:?} and strides {strides:?}, whose first element is element {offset} of its region (dtype {}), reaches {needed} bytes \
             from the start of its region, but the region has {len_bytes} bytes",
            dtype.name()
        )),
    }
}

fn check_fits(shape: &[usize], strides: Option<&[usize]>, offset: usize, dtype: DType, len_bytes: u64) -> Result<()> {
    if let Some(strides) = strides
        && strides.len() != shape.len()
    {
        return Err(Error::Launch(format!(
            "a view needs one stride per axis: the shape {shape:?} has {} axes, the strides {strides:?} have {}",
            shape.len(),
            strides.len()
        )));
    }
    match bytes_of(shape, strides, offset, dtype) {
        Some(needed) if needed <= len_bytes => Ok(()),
        _ => Err(too_big(shape, strides, offset, dtype, len_bytes)),
    }
}

/// What a tensor is made of, for a launch.
pub(crate) enum Backing<'a> {
    /// A region the host vouched for: the launch passes its address.
    Raw,
    /// A cudarc slice or view that is read: the launch gives it to cudarc's launch builder.
    Read(&'a dyn sealed::Read),
    /// A shared, immutable cudarc byte buffer (`Arc<CudaSlice<u8>>`) that is read: lets a `'static` tensor (e.g. from [`crate::WeightArena`])
    /// keep its device memory alive without borrowing a local slice.
    Shared(Arc<CudaSlice<u8>>),
    /// A cudarc slice or view that is written.
    Write(&'a mut dyn sealed::Write),
    /// An owned writable cudarc byte buffer (`CudaSlice<u8>`): lets a `'static` mutable tensor (e.g. an input/output captured by
    /// [`crate::CapturedPlan<'static>`]) keep its device memory alive without borrowing a local slice.
    Owned(CudaSlice<u8>),
}

/// The read-only subset of [`Backing`], which is both `Send` and `Sync`: held by [`crate::WeightedRun`] so a weighted run can be shared across
/// threads without `unsafe`.
pub(crate) enum ReadBacking<'a> {
    Raw,
    Read(&'a dyn sealed::Read),
    Shared(Arc<CudaSlice<u8>>),
}

/// A read-only [`TensorArg`] (`Send + Sync`): what [`crate::WeightedRun`] stores for each bound weight.
pub(crate) struct ReadTensorArg<'a> {
    ptr: u64,
    shape: Cow<'a, [usize]>,
    strides: Option<Cow<'a, [usize]>>,
    byte_offset: u64,
    dtype: DType,
    device: i32,
    context: Option<usize>,
    owner: Option<Arc<CudaStream>>,
    backing: ReadBacking<'a>,
}

impl<'a> ReadTensorArg<'a> {
    /// The same tensor, sharing this one as a [`TensorArg`].
    pub(crate) fn share(&self) -> TensorArg<'_> {
        let backing = match &self.backing {
            ReadBacking::Raw => Backing::Raw,
            ReadBacking::Read(memory) => Backing::Read(*memory),
            ReadBacking::Shared(slice) => Backing::Shared(Arc::clone(slice)),
        };
        TensorArg {
            ptr: self.ptr,
            shape: Cow::Borrowed(&self.shape),
            strides: self.strides.as_deref().map(Cow::Borrowed),
            byte_offset: self.byte_offset,
            dtype: self.dtype,
            device: self.device,
            context: self.context,
            owner: self.owner.clone(),
            access: Access::In,
            backing,
        }
    }

    /// The same tensor, sharing this one as a [`TensorArg`] with the weight's own lifetime `'a` (not borrowing `self`): lets
    /// [`crate::WeightedRun::capture`] capture a plan without borrowing the `WeightedRun` itself when `'a` is `'static`.
    pub(crate) fn share_owned(&self) -> TensorArg<'a> {
        let backing = match &self.backing {
            ReadBacking::Raw => Backing::Raw,
            ReadBacking::Read(memory) => Backing::Read(*memory),
            ReadBacking::Shared(slice) => Backing::Shared(Arc::clone(slice)),
        };
        TensorArg {
            ptr: self.ptr,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            byte_offset: self.byte_offset,
            dtype: self.dtype,
            device: self.device,
            context: self.context,
            owner: self.owner.clone(),
            access: Access::In,
            backing,
        }
    }

    /// The facts of this tensor with no hold on its memory: for a check that launches nothing.
    pub(crate) fn facts(&self) -> TensorArg<'_> {
        TensorArg {
            ptr: self.ptr,
            shape: Cow::Borrowed(&self.shape),
            strides: self.strides.as_deref().map(Cow::Borrowed),
            byte_offset: self.byte_offset,
            dtype: self.dtype,
            device: self.device,
            context: self.context,
            owner: None,
            access: Access::In,
            backing: Backing::Raw,
        }
    }
}

/// The facts about one tensor that a launch checks, without the element type in the Rust type (what [`TensorRef`] and
/// [`TensorMut`] turn into with `into_arg`). Build one with [`TensorArg::new`] to launch a kernel without a generated launcher.
///
/// It borrows the memory it is made of for `'a` (so it cannot outlive a `CudaSlice`, nor the region of an `unsafe` constructor whose
/// lifetime was bound), it is used once (it is not `Copy` or `Clone`: it may hold the exclusive borrow of a slice that is written),
/// and it says what the kernel may do to it ([`Access`]), which a launch checks against the parameter it is given for.
pub struct TensorArg<'a> {
    /// The address of the first element (for a view, `base + offset * itemsize`).
    pub(crate) ptr: u64,
    pub(crate) shape: Cow<'a, [usize]>,
    /// The element strides of a view; `None` is a dense, row-major tensor.
    pub(crate) strides: Option<Cow<'a, [usize]>>,
    /// Bytes from the start of the cudarc slice to the first element (0 unless it is a view): the launch hands cudarc a view of the bytes
    /// from there, so that the kernel is given this tensor's address and cudarc still tracks the slice.
    pub(crate) byte_offset: u64,
    pub(crate) dtype: DType,
    pub(crate) device: i32,
    /// The `CUcontext` the memory was allocated in, when it is known (it is for cudarc memory): a tensor of another context on the
    /// same device is refused.
    pub(crate) context: Option<usize>,
    /// The stream cudarc memory was allocated on (and will be freed on), when the tensor is cudarc memory: a launch on another stream
    /// makes it wait for the kernel (see `memory`).
    pub(crate) owner: Option<Arc<CudaStream>>,
    pub(crate) access: Access,
    pub(crate) backing: Backing<'a>,
}

impl std::fmt::Debug for TensorArg<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TensorArg")
            .field("addr", &format_args!("{:#x}", self.ptr))
            .field("shape", &self.shape.as_ref())
            .field("strides", &self.strides.as_deref())
            .field("dtype", &self.dtype)
            .field("device", &self.device)
            .field("access", &self.access)
            .field(
                "backing",
                &match self.backing {
                    Backing::Raw => "a region the host vouched for",
                    Backing::Read(_) => "a cudarc slice, read",
                    Backing::Shared(_) => "a shared cudarc byte buffer, read",
                    Backing::Write(_) => "a cudarc slice, written",
                    Backing::Owned(_) => "an owned cudarc byte buffer, written",
                },
            )
            .finish_non_exhaustive()
    }
}

impl<'a> TensorArg<'a> {
    /// A contiguous row-major tensor of `dtype` and `shape` in the region `ptr`, on the device the region is on, which the kernel
    /// may use as `access` says: [`Access::In`] it reads, [`Access::Out`] it writes, [`Access::InOut`] it does both. A launch refuses a
    /// tensor that is `In` for a parameter that is `Out` or `InOut`.
    ///
    /// Refused when the shape needs more bytes than the region has: a launch can then never touch memory the host did not vouch for.
    pub fn new(ptr: DevicePtr<'a>, shape: &'a [usize], dtype: DType, access: Access) -> Result<Self> {
        check_fits(shape, None, 0, dtype, ptr.len_bytes())?;
        Ok(Self {
            ptr: ptr.addr(),
            shape: Cow::Borrowed(shape),
            strides: None,
            byte_offset: 0,
            dtype,
            device: ptr.device(),
            context: None,
            owner: None,
            access,
            backing: Backing::Raw,
        })
    }

    /// A view of `dtype` and `shape` with element `strides` in the region `ptr`, whose first element is element `offset` of the region
    /// (the address of the view is `ptr + offset * itemsize`): for a parameter the manifest declares strided. A tensor made with
    /// [`TensorArg::new`] is the view with the dense row-major strides.
    ///
    /// Refused when the view reaches further than the region: the view's extent (one more than the largest element offset it reaches, which
    /// a stride of 0, as of an expanded view, does not add to) counted from its first element must fit the bytes the region has, so a
    /// launch can never touch memory the host did not vouch for. The strides are unsigned: a view that walks backwards is not
    /// representable.
    pub fn new_strided(
        ptr: DevicePtr<'a>,
        shape: &'a [usize],
        strides: &'a [usize],
        offset: usize,
        dtype: DType,
        access: Access,
    ) -> Result<Self> {
        check_fits(shape, Some(strides), offset, dtype, ptr.len_bytes())?;
        let byte_offset = byte_offset_of(offset, dtype, ptr.len_bytes())?;
        let addr = ptr
            .addr()
            .checked_add(byte_offset)
            .ok_or_else(|| Error::Launch("an offset past the end of the address space".to_owned()))?;
        Ok(Self {
            ptr: addr,
            shape: Cow::Borrowed(shape),
            strides: Some(Cow::Borrowed(strides)),
            byte_offset: 0, // a region has nothing cudarc tracks: the address is all
            dtype,
            device: ptr.device(),
            context: None,
            owner: None,
            access,
            backing: Backing::Raw,
        })
    }

    /// A contiguous row-major read-only tensor of `dtype` and `shape` starting at `byte_offset` inside a shared immutable cudarc byte buffer
    /// (`Arc<CudaSlice<u8>>`), with `'static` lifetime: the tensor holds a clone of the `Arc`, keeping the device memory alive without
    /// borrowing a local slice (and tracked by cudarc and this crate's stream ordering exactly like [`TensorRef::from_cuda`]).
    ///
    /// Refused when `byte_offset` is past the end of `slice` or when the tensor needs more bytes than remain from `byte_offset` on.
    pub fn from_shared(
        slice: Arc<CudaSlice<u8>>,
        byte_offset: u64,
        shape: Vec<usize>,
        dtype: DType,
    ) -> Result<TensorArg<'static>> {
        let region = sealed::Memory::region(&*slice);
        if byte_offset > region.len_bytes {
            return Err(Error::Launch(format!(
                "the byte offset {byte_offset} is past the end of a shared buffer of {} bytes",
                region.len_bytes
            )));
        }
        check_fits(&shape, None, 0, dtype, region.len_bytes - byte_offset)?;
        if byte_offset != 0 && sealed::Read::bytes_from(&*slice, byte_offset).is_none() {
            return Err(Error::Launch(format!(
                "a tensor that starts at byte offset {byte_offset} has no bytes in a shared buffer of {} bytes",
                region.len_bytes
            )));
        }
        let ptr = region
            .addr
            .checked_add(byte_offset)
            .ok_or_else(|| Error::Launch("an offset past the end of the address space".to_owned()))?;
        Ok(TensorArg {
            ptr,
            shape: Cow::Owned(shape),
            strides: None,
            byte_offset,
            dtype,
            device: region.ordinal,
            context: Some(region.context),
            owner: Some(region.owner),
            access: Access::In,
            backing: Backing::Shared(slice),
        })
    }

    /// A contiguous row-major writable tensor of `dtype` and `shape` owning a cudarc byte buffer (`CudaSlice<u8>`), with `'static`
    /// lifetime.
    ///
    /// Moving ownership of the buffer into a [`TensorArg<'static>`] allows [`crate::PlanRun::capture`] and [`crate::WeightedRun::capture`]
    /// to return a self-contained [`crate::CapturedPlan<'static>`] that owns its inputs, outputs, and taps with zero `unsafe`, exposing them
    /// between replays via [`crate::CapturedPlan::external`], [`crate::CapturedPlan::external_mut`], and [`crate::CapturedPlan::tap`].
    ///
    /// Refused when the shape needs more bytes than `slice` has.
    pub fn from_owned(slice: CudaSlice<u8>, shape: Vec<usize>, dtype: DType) -> Result<TensorArg<'static>> {
        let region = sealed::Memory::region(&slice);
        check_fits(&shape, None, 0, dtype, region.len_bytes)?;
        Ok(TensorArg {
            ptr: region.addr,
            shape: Cow::Owned(shape),
            strides: None,
            byte_offset: 0,
            dtype,
            device: region.ordinal,
            context: Some(region.context),
            owner: Some(region.owner),
            access: Access::InOut,
            backing: Backing::Owned(slice),
        })
    }

    /// The device address.
    pub fn addr(&self) -> u64 {
        self.ptr
    }

    /// The same tensor, borrowing this one: for a call that hands it to a launch and keeps it (a written slice is reborrowed exclusively),
    /// or to shorten a `'static` read-only tensor (such as one from [`crate::WeightArena::tensor`]) to match local [`TensorMut`] arguments
    /// in the same `&mut [TensorArg<'_>]` slice.
    pub fn reborrow(&mut self) -> TensorArg<'_> {
        TensorArg {
            ptr: self.ptr,
            shape: Cow::Borrowed(&self.shape),
            strides: self.strides.as_deref().map(Cow::Borrowed),
            byte_offset: self.byte_offset,
            dtype: self.dtype,
            device: self.device,
            context: self.context,
            owner: self.owner.clone(),
            access: self.access,
            backing: match &mut self.backing {
                Backing::Raw => Backing::Raw,
                Backing::Read(memory) => Backing::Read(*memory),
                Backing::Shared(slice) => Backing::Shared(Arc::clone(slice)),
                Backing::Write(memory) => Backing::Write(&mut **memory),
                Backing::Owned(slice) => Backing::Write(slice),
            },
        }
    }

    /// Convert a read-only tensor into a `Send + Sync` [`ReadTensorArg`] (used by [`crate::WeightedRun`]). `None` for a writable tensor.
    pub(crate) fn into_read_only(self) -> Option<ReadTensorArg<'a>> {
        if self.access != Access::In {
            return None;
        }
        let backing = match self.backing {
            Backing::Raw => ReadBacking::Raw,
            Backing::Read(memory) => ReadBacking::Read(memory),
            Backing::Shared(slice) => ReadBacking::Shared(slice),
            Backing::Write(_) | Backing::Owned(_) => return None,
        };
        Some(ReadTensorArg {
            ptr: self.ptr,
            shape: self.shape,
            strides: self.strides,
            byte_offset: self.byte_offset,
            dtype: self.dtype,
            device: self.device,
            context: self.context,
            owner: self.owner,
            backing,
        })
    }

    /// The facts of this tensor (address, shape, strides, dtype, device, access) with no hold on its memory: for a check that launches nothing.
    pub(crate) fn facts(&self) -> TensorArg<'_> {
        TensorArg {
            ptr: self.ptr,
            shape: Cow::Borrowed(&self.shape),
            strides: self.strides.as_deref().map(Cow::Borrowed),
            byte_offset: self.byte_offset,
            dtype: self.dtype,
            device: self.device,
            context: self.context,
            owner: None,
            access: self.access,
            backing: Backing::Raw,
        }
    }

    /// The shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The element strides of a view (`None`: a dense, row-major tensor).
    pub fn strides(&self) -> Option<&[usize]> {
        self.strides.as_deref()
    }

    /// The element type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// The device ordinal.
    pub fn device(&self) -> i32 {
        self.device
    }

    /// What the kernel may do to the tensor.
    pub fn access(&self) -> Access {
        self.access
    }
}

macro_rules! tensor_type {
    ($(#[$doc:meta])* $name:ident, $access:expr) => {
        $(#[$doc])*
        ///
        /// It is made from a cudarc slice or view (`from_cuda`, no `unsafe`: the length is known, the borrow keeps the memory alive, making
        /// it records nothing on the slice, and the launch gives the slice to cudarc and makes the slice's own stream wait for the
        /// kernel: see [`Kernel::launch`](crate::Kernel::launch)) or from a region the host vouches for (`new`, from a
        /// [`DevicePtr`], which nothing tracks); either way it is refused when the shape needs more bytes than the memory has. It is not `Copy`, and a
        /// launcher takes it by value. It has no address to give back as a region: only [`addr`](Self::addr), a number.
        pub struct $name<'a, T: Element> {
            arg: TensorArg<'a>,
            _marker: PhantomData<T>,
        }

        impl<T: Element> std::fmt::Debug for $name<'_, T> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_tuple(stringify!($name)).field(&self.arg).finish()
            }
        }

        impl<'a, T: Element> $name<'a, T> {
            /// A contiguous row-major tensor of `shape` in the region `ptr`.
            pub fn new(ptr: DevicePtr<'a>, shape: &'a [usize]) -> Result<Self> {
                Ok(Self { arg: TensorArg::new(ptr, shape, T::DTYPE, $access)?, _marker: PhantomData })
            }

            /// A view of `shape` with element `strides` in the region `ptr`, whose first element is element `offset` of the region (see
            /// [`TensorArg::new_strided`]): refused when it reaches further than the region.
            pub fn new_strided(
                ptr: DevicePtr<'a>,
                shape: &'a [usize],
                strides: &'a [usize],
                offset: usize,
            ) -> Result<Self> {
                Ok(Self { arg: TensorArg::new_strided(ptr, shape, strides, offset, T::DTYPE, $access)?, _marker: PhantomData })
            }

            /// The device address, a plain number: it cannot be turned back into a tensor without `unsafe`
            /// ([`DevicePtr::from_raw`]).
            pub fn addr(&self) -> u64 {
                self.arg.ptr
            }

            /// The shape.
            pub fn shape(&self) -> &[usize] {
                self.arg.shape()
            }

            /// The element strides of a view (`None`: a dense, row-major tensor).
            pub fn strides(&self) -> Option<&[usize]> {
                self.arg.strides()
            }

            /// The device ordinal.
            pub fn device(&self) -> i32 {
                self.arg.device
            }

            /// The number of elements, the product of the sizes, exactly: `None` when it does not fit a `usize`. Only a view has that
            /// many (one broadcast along huge axes, `[usize::MAX, 2]` with strides `[0, 0]`, fits in an element of memory); a dense tensor
            /// fits its memory, so its count always fits.
            pub fn elements(&self) -> Option<usize> {
                let shape = self.arg.shape();
                if shape.contains(&0) {
                    return Some(0); // whatever the other sizes are
                }
                shape.iter().try_fold(1usize, |count, size| count.checked_mul(*size))
            }

            /// The same tensor without its element type in the Rust type, for [`Kernel::launch`](crate::Kernel::launch). It keeps
            /// the borrow of what it is made of.
            pub fn into_arg(self) -> TensorArg<'a> {
                self.arg
            }
        }
    };
}

tensor_type!(
    /// A tensor a kernel only reads (an `In` parameter).
    TensorRef,
    Access::In
);
tensor_type!(
    /// A tensor a kernel writes (an `Out` or `InOut` parameter).
    TensorMut,
    Access::InOut
);

impl<'a, T: Element> TensorRef<'a, T> {
    /// A tensor over a cudarc `CudaSlice` or `CudaView`, whose length is known. The slice may hold any type: its bytes are the
    /// tensor's elements, as `T` says. The tensor borrows the slice (so it is gone before the slice is), making it records nothing on
    /// the slice (it only waits, on the slice's own stream, for the slice's last write), and a launch gives the slice to cudarc as a
    /// read, on the stream it launches on, and makes the slice's own stream wait for the kernel.
    pub fn from_cuda<S: CudaRead + 'a>(slice: &'a S, shape: &'a [usize]) -> Result<Self> {
        Self::over(slice, shape, None, 0)
    }

    /// A view over a cudarc `CudaSlice` or `CudaView`: `shape`, element `strides`, and the element `offset` of its first element from the
    /// start of the slice (the kernel is given the address `slice + offset * itemsize`). For a parameter the manifest declares strided
    /// (`Strided[...]` in Python); any element strides and any offset are accepted by the tensor, a launch checks them against the
    /// parameter (a stride that the binary fixes, the alignment it was compiled for, the extent it indexes with `i32`).
    ///
    /// Refused when the view reaches further than the slice (its extent, counted from its first element, must fit) and when the strides do
    /// not have one entry per axis. The view may start at any byte (a `bf16` view of a `CudaSlice<f32>` may start at an odd element).
    /// Everything else is as for [`TensorRef::from_cuda`]: the tensor borrows the slice, records nothing on it, and a launch hands cudarc the
    /// slice's bytes from the first element on, on the stream it launches on, so cudarc's ordering of the slice is what it is for a dense
    /// tensor.
    pub fn from_cuda_strided<S: CudaRead + 'a>(
        slice: &'a S,
        shape: &'a [usize],
        strides: &'a [usize],
        offset: usize,
    ) -> Result<Self> {
        Self::over(slice, shape, Some(strides), offset)
    }

    /// A contiguous row-major read-only tensor starting at `byte_offset` inside a shared immutable cudarc byte buffer
    /// (`Arc<CudaSlice<u8>>`), with `'static` lifetime; see [`TensorArg::from_shared`].
    pub fn from_shared(
        slice: Arc<CudaSlice<u8>>,
        byte_offset: u64,
        shape: Vec<usize>,
    ) -> Result<TensorRef<'static, T>> {
        Ok(TensorRef { arg: TensorArg::from_shared(slice, byte_offset, shape, T::DTYPE)?, _marker: PhantomData })
    }

    fn over<S: CudaRead + 'a>(
        slice: &'a S,
        shape: &'a [usize],
        strides: Option<&'a [usize]>,
        offset: usize,
    ) -> Result<Self> {
        let region = sealed::Memory::region(slice);
        check_fits(shape, strides, offset, T::DTYPE, region.len_bytes)?;
        let byte_offset = byte_offset_of(offset, T::DTYPE, region.len_bytes)?;
        if byte_offset != 0 && slice.bytes_from(byte_offset).is_none() {
            return Err(unaligned_view(offset, byte_offset));
        }
        let arg = TensorArg {
            ptr: region.addr + byte_offset,
            shape: Cow::Borrowed(shape),
            strides: strides.map(Cow::Borrowed),
            byte_offset,
            dtype: T::DTYPE,
            device: region.ordinal,
            context: Some(region.context),
            owner: Some(region.owner),
            access: Access::In,
            backing: Backing::Read(slice),
        };
        Ok(Self { arg, _marker: PhantomData })
    }
}

impl<'a, T: Element> TensorMut<'a, T> {
    /// A tensor over a cudarc `CudaSlice` or `CudaViewMut` that the kernel writes; see [`TensorRef::from_cuda`]. It holds the
    /// exclusive borrow of the slice, and a launch gives the slice to cudarc as a write.
    pub fn from_cuda<S: CudaWrite + 'a>(slice: &'a mut S, shape: &'a [usize]) -> Result<Self> {
        Self::over(slice, shape, None, 0)
    }

    /// A view over a cudarc `CudaSlice` or `CudaViewMut` that the kernel writes: see [`TensorRef::from_cuda_strided`]. (The binaries of a
    /// manifest only take a strided pointer that is read, so a launch refuses it for a parameter that is written and not contiguous.)
    pub fn from_cuda_strided<S: CudaWrite + 'a>(
        slice: &'a mut S,
        shape: &'a [usize],
        strides: &'a [usize],
        offset: usize,
    ) -> Result<Self> {
        Self::over(slice, shape, Some(strides), offset)
    }

    /// A contiguous row-major writable tensor owning a cudarc byte buffer (`CudaSlice<u8>`), with `'static` lifetime; see
    /// [`TensorArg::from_owned`].
    pub fn from_owned(slice: CudaSlice<u8>, shape: Vec<usize>) -> Result<TensorMut<'static, T>> {
        Ok(TensorMut { arg: TensorArg::from_owned(slice, shape, T::DTYPE)?, _marker: PhantomData })
    }

    fn over<S: CudaWrite + 'a>(
        slice: &'a mut S,
        shape: &'a [usize],
        strides: Option<&'a [usize]>,
        offset: usize,
    ) -> Result<Self> {
        let region = sealed::Memory::region(&*slice);
        check_fits(shape, strides, offset, T::DTYPE, region.len_bytes)?;
        let byte_offset = byte_offset_of(offset, T::DTYPE, region.len_bytes)?;
        if byte_offset != 0 && slice.bytes_from_mut(byte_offset).is_none() {
            return Err(unaligned_view(offset, byte_offset));
        }
        let arg = TensorArg {
            ptr: region.addr + byte_offset,
            shape: Cow::Borrowed(shape),
            strides: strides.map(Cow::Borrowed),
            byte_offset,
            dtype: T::DTYPE,
            device: region.ordinal,
            context: Some(region.context),
            owner: Some(region.owner),
            access: Access::InOut,
            backing: Backing::Write(slice),
        };
        Ok(Self { arg, _marker: PhantomData })
    }
}

/// A tensor that a launch only reads, given either read-only ([`TensorRef`]: a shared borrow, which other launches may share) or
/// writable ([`TensorMut`]: an exclusive borrow, which a captured plan can hand back for writing new contents between replays, see
/// [`CapturedPlan::external_mut`](crate::CapturedPlan::external_mut)). What the typed plan runners of `tilefish.hosts.rust.emit_plan` take for
/// an input or a weight: `x.into()` from either.
#[derive(Debug)]
pub enum Readable<'a, T: Element> {
    /// Given read-only.
    Ref(TensorRef<'a, T>),
    /// Given writable (the launch still only reads it).
    Mut(TensorMut<'a, T>),
}

impl<'a, T: Element> From<TensorRef<'a, T>> for Readable<'a, T> {
    fn from(t: TensorRef<'a, T>) -> Self {
        Self::Ref(t)
    }
}

impl<'a, T: Element> From<TensorMut<'a, T>> for Readable<'a, T> {
    fn from(t: TensorMut<'a, T>) -> Self {
        Self::Mut(t)
    }
}

impl<'a, T: Element> Readable<'a, T> {
    /// The tensor without its element type in the Rust type; it keeps the borrow of what it is made of.
    pub fn into_arg(self) -> TensorArg<'a> {
        match self {
            Self::Ref(t) => t.into_arg(),
            Self::Mut(t) => t.into_arg(),
        }
    }
}

/// The bytes from the start of the slice to a view's first element: `offset` elements of `dtype` (already known to fit `len_bytes`).
fn byte_offset_of(offset: usize, dtype: DType, len_bytes: u64) -> Result<u64> {
    (offset as u64).checked_mul(dtype.size() as u64).filter(|b| *b <= len_bytes).ok_or_else(|| {
        Error::Launch(format!("the element offset {offset} is past the end of a region of {len_bytes} bytes"))
    })
}

fn unaligned_view(offset: usize, byte_offset: u64) -> Error {
    Error::Launch(format!("a view that starts at element {offset} ({byte_offset} bytes) has no bytes in this slice"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtypes_round_trip_through_their_names() {
        for d in [DType::Bf16, DType::F16, DType::F32, DType::I32, DType::I64, DType::U8, DType::E4m3, DType::E5m2] {
            assert_eq!(DType::from_name(d.name()), Some(d));
        }
        assert_eq!(DType::from_name("e2m1"), None);
        assert_eq!(DType::F32.size(), 4);
        assert_eq!(DType::E4m3.pointer_type(), "*fp8e4nv");
    }
}
