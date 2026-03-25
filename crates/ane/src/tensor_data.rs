use std::ops::{Deref, DerefMut};
use std::ptr;

use objc2::rc::Retained;
use objc2_io_surface::{IOSurface, IOSurfaceLockOptions};

use crate::io_surface::IOSurfaceExt;
use crate::Shape;

/// IOSurface-backed tensor storage for ANE I/O.
///
/// The underlying IOSurface is sized for **fp16** (2 bytes per element).
/// MIL function signatures declare inputs/outputs as `tensor<fp16, ...>`.
/// CPU-side staging converts f32→fp16 on write, fp16→f32 on read.
///
/// For zero-copy fp32 access (with automatic conversion), use
/// [`as_f32_slice`](Self::as_f32_slice) and [`as_f32_slice_mut`](Self::as_f32_slice_mut).
/// For direct fp16 bit access, use
/// [`as_f16_bits_slice`](Self::as_f16_bits_slice) and [`as_f16_bits_slice_mut`](Self::as_f16_bits_slice_mut).
pub struct TensorData {
    surface: Retained<IOSurface>,
    shape: Shape,
    /// Scratch buffer for f32↔f16 conversion (avoids alloc per lock)
    f32_buf: std::cell::UnsafeCell<Vec<f32>>,
}

unsafe impl Send for TensorData {}
unsafe impl Sync for TensorData {}

impl TensorData {
    /// Allocate an empty IOSurface sized for the given shape (fp16 = 2 bytes/element).
    pub fn new(shape: Shape) -> Self {
        let elements = shape.total_elements();
        let byte_count = elements * 2; // fp16 = 2 bytes
        let surface = IOSurface::with_byte_count(byte_count);
        Self {
            surface,
            shape,
            f32_buf: std::cell::UnsafeCell::new(vec![0.0f32; elements]),
        }
    }

    /// Allocate an IOSurface and write fp32 data into it (converts to fp16).
    pub fn with_f32(data: &[f32], shape: Shape) -> Self {
        let tensor_data = Self::new(shape);
        tensor_data.copy_from_f32(data);
        tensor_data
    }

    /// Allocate an IOSurface and write fp16 bit-patterns into it directly.
    pub fn with_f16_bits(data: &[u16], shape: Shape) -> Self {
        let tensor_data = Self::new(shape);
        tensor_data.copy_from_f16_bits(data);
        tensor_data
    }

    /// Wrap an existing IOSurface.
    pub fn from_surface(surface: Retained<IOSurface>, shape: Shape) -> Self {
        let elements = shape.total_elements();
        Self {
            surface,
            shape,
            f32_buf: std::cell::UnsafeCell::new(vec![0.0f32; elements]),
        }
    }

    /// Write fp32 data into the surface (converts to fp16 via NEON SIMD).
    pub fn copy_from_f32(&self, data: &[f32]) {
        let element_count = self.shape.total_elements();
        assert_eq!(
            data.len(),
            element_count,
            "data length ({}) does not match tensor element count ({})",
            data.len(),
            element_count,
        );
        unsafe {
            self.surface
                .lockWithOptions_seed(IOSurfaceLockOptions(0), ptr::null_mut());
            let dst = std::slice::from_raw_parts_mut(
                self.surface.baseAddress().as_ptr().cast::<u16>(),
                element_count,
            );
            crate::neon_convert::f32_to_f16_bulk(data, dst);
            self.surface
                .unlockWithOptions_seed(IOSurfaceLockOptions(0), ptr::null_mut());
        }
    }

    /// Write fp16 bit-patterns into the surface directly.
    pub fn copy_from_f16_bits(&self, data: &[u16]) {
        let element_count = self.shape.total_elements();
        assert_eq!(
            data.len(),
            element_count,
            "data length ({}) does not match tensor element count ({})",
            data.len(),
            element_count,
        );
        unsafe {
            self.surface
                .lockWithOptions_seed(IOSurfaceLockOptions(0), ptr::null_mut());
            let dst = std::slice::from_raw_parts_mut(
                self.surface.baseAddress().as_ptr().cast::<u16>(),
                element_count,
            );
            dst.copy_from_slice(data);
            self.surface
                .unlockWithOptions_seed(IOSurfaceLockOptions(0), ptr::null_mut());
        }
    }

    /// Lock the surface and return an RAII guard exposing `&[f32]`.
    /// The guard reads fp16 from the surface and presents it as f32 via a scratch buffer.
    /// **Note:** This is a COPY, not a zero-copy view. Writes to the returned slice
    /// do NOT propagate back to the IOSurface. Use `as_f32_slice_mut` for writes.
    pub fn as_f32_slice(&self) -> LockedSlice<'_> {
        let element_count = self.shape.total_elements();
        self.surface
            .lockWithOptions_seed(IOSurfaceLockOptions::ReadOnly, ptr::null_mut());
        // Convert fp16 → f32 into scratch buffer via NEON SIMD
        let buf = unsafe { &mut *self.f32_buf.get() };
        unsafe {
            let src = std::slice::from_raw_parts(
                self.surface.baseAddress().as_ptr().cast::<u16>(),
                element_count,
            );
            crate::neon_convert::f16_to_f32_bulk(src, buf);
        }
        LockedSlice {
            surface: &self.surface,
            pointer: buf.as_ptr(),
            element_count,
        }
    }

    /// Lock the surface for writing and return an RAII guard exposing `&mut [f32]`.
    /// Writes to the returned slice are converted to fp16 and flushed to the IOSurface
    /// when the guard is dropped.
    pub fn as_f32_slice_mut(&self) -> LockedSliceMut<'_> {
        let element_count = self.shape.total_elements();
        self.surface
            .lockWithOptions_seed(IOSurfaceLockOptions(0), ptr::null_mut());
        let buf = unsafe { &mut *self.f32_buf.get() };
        // NOTE: we do NOT read current surface data into the buffer.
        // The caller must write ALL needed data before the guard is dropped.
        // This saves one full fp16→f32 conversion per lock (massive perf win).
        // If you need read-modify-write, use as_f32_slice() first then as_f32_slice_mut().
        LockedSliceMut {
            surface: &self.surface,
            pointer: buf.as_mut_ptr(),
            element_count,
        }
    }

    /// Lock the surface and return an RAII guard exposing `&[u16]`.
    /// The returned slice is a direct fp16 bit view over the IOSurface contents.
    pub fn as_f16_bits_slice(&self) -> LockedF16BitsSlice<'_> {
        let element_count = self.shape.total_elements();
        self.surface
            .lockWithOptions_seed(IOSurfaceLockOptions::ReadOnly, ptr::null_mut());
        LockedF16BitsSlice {
            surface: &self.surface,
            pointer: self.surface.baseAddress().as_ptr().cast::<u16>(),
            element_count,
        }
    }

    /// Lock the surface and return an RAII guard exposing `&mut [u16]`.
    /// The returned slice is a direct mutable fp16 bit view over the IOSurface contents.
    pub fn as_f16_bits_slice_mut(&self) -> LockedF16BitsSliceMut<'_> {
        let element_count = self.shape.total_elements();
        self.surface
            .lockWithOptions_seed(IOSurfaceLockOptions(0), ptr::null_mut());
        LockedF16BitsSliceMut {
            surface: &self.surface,
            pointer: self.surface.baseAddress().as_ptr().cast::<u16>(),
            element_count,
        }
    }

    /// Read the surface contents back as fp32 values (allocating).
    pub fn read_f32(&self) -> Box<[f32]> {
        let slice = self.as_f32_slice();
        slice.to_vec().into_boxed_slice()
    }

    /// Read the surface contents back as fp16 bit-patterns (allocating).
    pub fn read_f16_bits(&self) -> Box<[u16]> {
        let slice = self.as_f16_bits_slice();
        slice.to_vec().into_boxed_slice()
    }

    pub fn shape(&self) -> Shape {
        self.shape
    }

    pub fn surface(&self) -> &IOSurface {
        &self.surface
    }
}

/// RAII guard that holds a read-only lock on an IOSurface and derefs to `&[u16]`.
pub struct LockedF16BitsSlice<'a> {
    surface: &'a IOSurface,
    pointer: *const u16,
    element_count: usize,
}

impl Deref for LockedF16BitsSlice<'_> {
    type Target = [u16];
    fn deref(&self) -> &[u16] {
        unsafe { std::slice::from_raw_parts(self.pointer, self.element_count) }
    }
}

impl Drop for LockedF16BitsSlice<'_> {
    fn drop(&mut self) {
        self.surface
            .unlockWithOptions_seed(IOSurfaceLockOptions::ReadOnly, ptr::null_mut());
    }
}

/// RAII guard that holds a read-write lock on an IOSurface and derefs to `&mut [u16]`.
pub struct LockedF16BitsSliceMut<'a> {
    surface: &'a IOSurface,
    pointer: *mut u16,
    element_count: usize,
}

impl Deref for LockedF16BitsSliceMut<'_> {
    type Target = [u16];
    fn deref(&self) -> &[u16] {
        unsafe { std::slice::from_raw_parts(self.pointer, self.element_count) }
    }
}

impl DerefMut for LockedF16BitsSliceMut<'_> {
    fn deref_mut(&mut self) -> &mut [u16] {
        unsafe { std::slice::from_raw_parts_mut(self.pointer, self.element_count) }
    }
}

impl Drop for LockedF16BitsSliceMut<'_> {
    fn drop(&mut self) {
        self.surface
            .unlockWithOptions_seed(IOSurfaceLockOptions(0), ptr::null_mut());
    }
}

#[cfg(test)]
mod tests {
    use half::f16;

    use super::TensorData;
    use crate::Shape;

    #[test]
    fn f16_bits_roundtrip_is_exact() {
        let shape = Shape::channels(4);
        let values = [1.0f32, -0.5, 3.25, 0.0];
        let bits: Vec<u16> = values
            .iter()
            .map(|&value| f16::from_f32(value).to_bits())
            .collect();

        let tensor = TensorData::with_f16_bits(&bits, shape);

        assert_eq!(&*tensor.read_f16_bits(), bits.as_slice());
        assert_eq!(&*tensor.as_f16_bits_slice(), bits.as_slice());
    }

    #[test]
    fn f16_bits_mutation_persists_without_conversion() {
        let shape = Shape::channels(4);
        let values = [0.25f32, -1.0, 2.5, 4.0];
        let bits: Vec<u16> = values
            .iter()
            .map(|&value| f16::from_f32(value).to_bits())
            .collect();
        let tensor = TensorData::new(shape);

        {
            let mut guard = tensor.as_f16_bits_slice_mut();
            guard.copy_from_slice(&bits);
        }

        assert_eq!(&*tensor.read_f16_bits(), bits.as_slice());
    }

    #[test]
    fn f32_roundtrip_matches_fp16_rounding() {
        let shape = Shape::channels(4);
        let values = [1.0f32, -0.333, 1000.5, 0.03125];
        let expected_bits: Vec<u16> = values
            .iter()
            .map(|&value| f16::from_f32(value).to_bits())
            .collect();
        let expected_f32: Vec<f32> = expected_bits
            .iter()
            .map(|&bits| f16::from_bits(bits).to_f32())
            .collect();

        let tensor = TensorData::with_f32(&values, shape);

        assert_eq!(&*tensor.read_f16_bits(), expected_bits.as_slice());
        assert_eq!(&*tensor.read_f32(), expected_f32.as_slice());
    }

    #[test]
    #[should_panic(expected = "does not match tensor element count")]
    fn copy_from_f32_panics_on_wrong_length() {
        let tensor = TensorData::new(Shape::channels(4));
        tensor.copy_from_f32(&[1.0, 2.0, 3.0]);
    }

    #[test]
    #[should_panic(expected = "does not match tensor element count")]
    fn copy_from_f16_bits_panics_on_wrong_length() {
        let tensor = TensorData::new(Shape::channels(4));
        tensor.copy_from_f16_bits(&[0x3c00, 0x4000, 0x4200]);
    }
}

/// RAII guard that holds a read-only lock on an IOSurface and derefs to `&[f32]`.
pub struct LockedSlice<'a> {
    surface: &'a IOSurface,
    pointer: *const f32,
    element_count: usize,
}

impl Deref for LockedSlice<'_> {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.pointer, self.element_count) }
    }
}

impl Drop for LockedSlice<'_> {
    fn drop(&mut self) {
        self.surface
            .unlockWithOptions_seed(IOSurfaceLockOptions::ReadOnly, ptr::null_mut());
    }
}

/// RAII guard that holds a read-write lock on an IOSurface and derefs to `&mut [f32]`.
pub struct LockedSliceMut<'a> {
    surface: &'a IOSurface,
    pointer: *mut f32,
    element_count: usize,
}

impl Deref for LockedSliceMut<'_> {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.pointer, self.element_count) }
    }
}

impl DerefMut for LockedSliceMut<'_> {
    fn deref_mut(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.pointer, self.element_count) }
    }
}

impl Drop for LockedSliceMut<'_> {
    fn drop(&mut self) {
        // Flush f32 scratch buffer → fp16 IOSurface via NEON SIMD
        unsafe {
            let src = std::slice::from_raw_parts(self.pointer, self.element_count);
            let dst = std::slice::from_raw_parts_mut(
                self.surface.baseAddress().as_ptr().cast::<u16>(),
                self.element_count,
            );
            crate::neon_convert::f32_to_f16_bulk(src, dst);
        }
        self.surface
            .unlockWithOptions_seed(IOSurfaceLockOptions(0), ptr::null_mut());
    }
}
