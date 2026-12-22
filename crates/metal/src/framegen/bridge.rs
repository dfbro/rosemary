//! The bridge library a launcher builds against NVIDIA's NGX SDK on the
//! player's own machine. Rosemary only knows the bridge's C functions, which
//! name no NGX type, so nothing of NVIDIA's is part of Rosemary.

use ash::vk;
use std::ffi::{CStr, c_char, c_void};

use crate::gpu::GpuImage;

/// The bridge's `GINROSE_DLSSG_ABI`; a bridge of another version is refused.
const ABI: u32 = 3;

/// `GINROSE_DLSS_FRAMES` and `GINROSE_DLSS_PICTURE`.
pub(super) const FRAMES: u32 = 1;
pub(super) const PICTURE: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Image {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
}

impl Image {
    pub(super) fn of(image: &GpuImage) -> Self {
        Self {
            image: image.image,
            view: image.view,
            format: image.format,
            width: image.width,
            height: image.height,
        }
    }
}

/// One picture for the bridge to clean up.
#[repr(C)]
#[derive(Default)]
pub(super) struct Picture {
    pub color: Image,
    pub depth: Image,
    pub motion: Image,
    pub output: Image,
    pub jitter_x: f32,
    pub jitter_y: f32,
    pub reset: u32,
}

/// One frame for the bridge. Matrices are row-major: clip = M * position.
#[repr(C)]
#[derive(Default)]
pub(super) struct Frame {
    pub backbuffer: Image,
    pub depth: Image,
    pub motion: Image,
    pub hudless: Image,
    pub output: Image,
    pub view_to_clip: [f32; 16],
    pub clip_to_view: [f32; 16],
    pub clip_to_prev_clip: [f32; 16],
    pub prev_clip_to_clip: [f32; 16],
    pub camera_position: [f32; 3],
    pub camera_up: [f32; 3],
    pub camera_right: [f32; 3],
    pub camera_forward: [f32; 3],
    pub camera_near: f32,
    pub camera_far: f32,
    pub camera_fov: f32,
    pub aspect_ratio: f32,
    pub depth_inverted: u32,
    pub reset: u32,
    /// Frames made between each two drawn, and which of them this is,
    /// from 1, the earliest.
    pub multi_frame_count: u32,
    pub multi_frame_index: u32,
}

type Names = unsafe extern "C" fn(*mut u32, *mut *const *const c_char) -> u32;
type DeviceNames = unsafe extern "C" fn(
    vk::Instance,
    vk::PhysicalDevice,
    *mut u32,
    *mut *const *const c_char,
) -> u32;
type Init = unsafe extern "C" fn(
    vk::Instance,
    vk::PhysicalDevice,
    vk::Device,
    vk::PFN_vkGetInstanceProcAddr,
    vk::PFN_vkGetDeviceProcAddr,
    *const c_char,
) -> u32;
type Create =
    unsafe extern "C" fn(vk::CommandBuffer, u32, u32, vk::Format, *mut *mut c_void) -> u32;
type Evaluate = unsafe extern "C" fn(*mut c_void, vk::CommandBuffer, *const Frame) -> u32;

type CreatePicture =
    unsafe extern "C" fn(vk::CommandBuffer, u32, u32, u32, u32, u32, *mut *mut c_void) -> u32;
type EvaluatePicture = unsafe extern "C" fn(*mut c_void, vk::CommandBuffer, *const Picture) -> u32;

pub(super) struct Bridge {
    instance_extensions: Names,
    device_extensions: DeviceNames,
    init: Init,
    create: Create,
    evaluate: Evaluate,
    create_picture: CreatePicture,
    evaluate_picture: EvaluatePicture,
    release: unsafe extern "C" fn(*mut c_void),
    multi_frame_max: unsafe extern "C" fn() -> u32,
}

/// A bridge call's failure: the NGX result code it returned.
pub(super) type Failure = u32;

fn outcome(result: u32) -> Result<(), Failure> {
    if result == 0 { Ok(()) } else { Err(result) }
}

/// Names a bridge returns, which stay valid while the library is loaded:
/// for the life of the process.
///
/// # Safety
///
/// `list` holds `count` NUL-terminated strings that are never freed.
unsafe fn names(count: u32, list: *const *const c_char) -> Vec<&'static CStr> {
    (0..count as usize)
        // SAFETY: as the caller promises.
        .map(|i| unsafe { CStr::from_ptr(*list.add(i)) })
        .collect()
}

impl Bridge {
    /// Load the bridge at `path` for good: its strings and NGX's state live
    /// until the process ends. `features` is what it will be used for.
    pub(super) fn open(path: &CStr, features: u32) -> Result<Self, String> {
        // SAFETY: a NUL-terminated path; the handle is never closed.
        let handle = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            // SAFETY: dlerror returns a string owned by the C library.
            let error = unsafe { libc::dlerror() };
            let error = if error.is_null() {
                "unknown error".into()
            } else {
                // SAFETY: as above.
                unsafe { CStr::from_ptr(error) }.to_string_lossy()
            };
            return Err(format!("cannot load {}: {error}", path.to_string_lossy()));
        }
        let symbol = |name: &CStr| {
            // SAFETY: a live handle and a NUL-terminated name.
            let address = unsafe { libc::dlsym(handle, name.as_ptr()) };
            if address.is_null() {
                Err(format!("the bridge has no {}", name.to_string_lossy()))
            } else {
                Ok(address)
            }
        };
        // SAFETY: each symbol is the bridge function of this signature, as
        // ginrose_dlssg.h of this ABI declares it.
        unsafe {
            let abi: unsafe extern "C" fn() -> u32 =
                std::mem::transmute(symbol(c"ginrose_dlssg_abi")?);
            let version = abi();
            if version != ABI {
                return Err(format!(
                    "the bridge is of ABI {version}, Rosemary needs {ABI}"
                ));
            }
            let use_features: unsafe extern "C" fn(u32) =
                std::mem::transmute(symbol(c"ginrose_dlssg_use")?);
            use_features(features);
            Ok(Self {
                instance_extensions: std::mem::transmute(symbol(
                    c"ginrose_dlssg_instance_extensions",
                )?),
                device_extensions: std::mem::transmute(symbol(c"ginrose_dlssg_device_extensions")?),
                init: std::mem::transmute(symbol(c"ginrose_dlssg_init")?),
                create: std::mem::transmute(symbol(c"ginrose_dlssg_create")?),
                evaluate: std::mem::transmute(symbol(c"ginrose_dlssg_evaluate")?),
                create_picture: std::mem::transmute(symbol(c"ginrose_dlss_picture_create")?),
                evaluate_picture: std::mem::transmute(symbol(c"ginrose_dlss_picture_evaluate")?),
                release: std::mem::transmute(symbol(c"ginrose_dlssg_release")?),
                multi_frame_max: std::mem::transmute(symbol(c"ginrose_dlssg_multi_frame_max")?),
            })
        }
    }

    pub(super) fn instance_extensions(&self) -> Result<Vec<&'static CStr>, Failure> {
        let (mut count, mut list) = (0, std::ptr::null());
        // SAFETY: both outputs live across the call.
        outcome(unsafe { (self.instance_extensions)(&mut count, &mut list) })?;
        // SAFETY: the bridge keeps its names until it shuts down, which
        // Rosemary never asks of it.
        Ok(unsafe { names(count, list) })
    }

    pub(super) fn device_extensions(
        &self,
        instance: vk::Instance,
        physical: vk::PhysicalDevice,
    ) -> Result<Vec<&'static CStr>, Failure> {
        let (mut count, mut list) = (0, std::ptr::null());
        // SAFETY: live handles; both outputs live across the call.
        outcome(unsafe { (self.device_extensions)(instance, physical, &mut count, &mut list) })?;
        // SAFETY: as for the instance's.
        Ok(unsafe { names(count, list) })
    }

    /// # Safety
    ///
    /// Live handles, the device made with every extension the bridge asked
    /// for.
    pub(super) unsafe fn init(
        &self,
        instance: vk::Instance,
        physical: vk::PhysicalDevice,
        device: vk::Device,
        instance_proc: vk::PFN_vkGetInstanceProcAddr,
        device_proc: vk::PFN_vkGetDeviceProcAddr,
        log_dir: &CStr,
    ) -> Result<(), Failure> {
        // SAFETY: as the caller promises.
        outcome(unsafe {
            (self.init)(
                instance,
                physical,
                device,
                instance_proc,
                device_proc,
                log_dir.as_ptr(),
            )
        })
    }

    /// # Safety
    ///
    /// Recording into `command_buffer`, after a successful [`Self::init`].
    pub(super) unsafe fn create(
        &self,
        command_buffer: vk::CommandBuffer,
        width: u32,
        height: u32,
        format: vk::Format,
    ) -> Result<*mut c_void, Failure> {
        let mut feature = std::ptr::null_mut();
        // SAFETY: as the caller promises.
        outcome(unsafe { (self.create)(command_buffer, width, height, format, &mut feature) })?;
        Ok(feature)
    }

    /// # Safety
    ///
    /// Recording into `command_buffer`; `feature` came from [`Self::create`]
    /// and every image of `frame` is live.
    pub(super) unsafe fn evaluate(
        &self,
        feature: *mut c_void,
        command_buffer: vk::CommandBuffer,
        frame: &Frame,
    ) -> Result<(), Failure> {
        // SAFETY: as the caller promises.
        outcome(unsafe { (self.evaluate)(feature, command_buffer, frame) })
    }

    /// # Safety
    ///
    /// Recording into `command_buffer`, after a successful [`Self::init`].
    pub(super) unsafe fn create_picture(
        &self,
        command_buffer: vk::CommandBuffer,
        drawn: (u32, u32),
        output: (u32, u32),
        depth_inverted: bool,
    ) -> Result<*mut c_void, Failure> {
        let mut feature = std::ptr::null_mut();
        // SAFETY: as the caller promises.
        outcome(unsafe {
            (self.create_picture)(
                command_buffer,
                drawn.0,
                drawn.1,
                output.0,
                output.1,
                u32::from(depth_inverted),
                &mut feature,
            )
        })?;
        Ok(feature)
    }

    /// # Safety
    ///
    /// Recording into `command_buffer`; `feature` came from
    /// [`Self::create_picture`] and every image of `picture` is live.
    pub(super) unsafe fn evaluate_picture(
        &self,
        feature: *mut c_void,
        command_buffer: vk::CommandBuffer,
        picture: &Picture,
    ) -> Result<(), Failure> {
        // SAFETY: as the caller promises.
        outcome(unsafe { (self.evaluate_picture)(feature, command_buffer, picture) })
    }

    /// # Safety
    ///
    /// `feature` came from this bridge, and no work using it is pending.
    pub(super) unsafe fn release(&self, feature: *mut c_void) {
        // SAFETY: as the caller promises.
        unsafe { (self.release)(feature) };
    }

    /// The most frames the device makes between each two drawn, after a
    /// successful [`Self::init`].
    pub(super) fn multi_frame_max(&self) -> u32 {
        // SAFETY: takes nothing; reads NGX's capabilities.
        unsafe { (self.multi_frame_max)() }.max(1)
    }
}
