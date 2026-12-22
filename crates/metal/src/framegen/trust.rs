//! What DLSS may take from the frames before, when only the camera's motion
//! is known. A program does not say how its bodies move: one that follows
//! the camera, or walks by itself, would be blended with what was behind it.
//!
//! `trust.comp` picks each pixel's motion by which of the camera's and none
//! at all explains it, and marks those neither does; `settle.comp` shows
//! them as drawn, without history.

use ash::vk;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::gpu::{self, Gpu};

/// The settled picture's format, which any color format is blitted from.
pub(super) const SETTLED: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
pub(super) const DISTRUST: vk::Format = vk::Format::R32_SFLOAT;

/// The workgroups' edge.
const GROUP: u32 = 8;

/// The error, as a share of a pixel's surrounding detail, from which its
/// history is distrusted, and wholly so.
const DISTRUSTED: [f32; 2] = [0.15, 0.5];

/// A compute pass over a picture: textures at its first bindings, then
/// images it writes, all in `GENERAL`.
struct Pass {
    gpu: &'static Gpu,
    textures: usize,
    sampler: vk::Sampler,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    /// One for each recording that may be pending, used in turn.
    sets: Vec<vk::DescriptorSet>,
    recorded: AtomicUsize,
}

impl Pass {
    fn new(
        gpu: &'static Gpu,
        code: &[u8],
        name: &str,
        (textures, images): (usize, usize),
        floats: usize,
        pending: usize,
    ) -> Result<Self, String> {
        let device = &gpu.device;
        let words = ash::util::read_spv(&mut std::io::Cursor::new(code))
            .map_err(|error| format!("{name} is not SPIR-V: {error}"))?;
        let texture = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
        let image = vk::DescriptorType::STORAGE_IMAGE;
        let bindings: Vec<_> = (0..textures + images)
            .map(|at| (at as u32, if at < textures { texture } else { image }))
            .collect();
        let set_layout =
            gpu.descriptor_set_layout(&bindings, vk::ShaderStageFlags::COMPUTE, false)?;
        let set_layouts = vec![set_layout; pending];
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size((floats * size_of::<f32>()) as u32)];
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts[..1])
            .push_constant_ranges(&push);
        // SAFETY: a well-formed create info on this live device.
        let pipeline_layout = unsafe { device.create_pipeline_layout(&info, None) }
            .map_err(|error| format!("vkCreatePipelineLayout failed with {error:?}"))?;
        let pipeline_layout = gpu::Guard::new(pipeline_layout, |layout| {
            // SAFETY: a layout of this device's that nothing uses yet.
            unsafe { device.destroy_pipeline_layout(layout, None) };
        });
        let module = gpu.create_shader_module(&words, name)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(*pipeline_layout);
        // SAFETY: every borrowed structure lives across the call.
        let pipeline =
            unsafe { device.create_compute_pipelines(gpu.pipeline_cache(), &[info], None) };
        // SAFETY: a pipeline keeps nothing of the module it was made from.
        unsafe { device.destroy_shader_module(module, None) };
        let pipeline = pipeline
            .map_err(|(_, error)| format!("vkCreateComputePipelines failed with {error:?}"))?[0];
        let pipeline = gpu::Guard::new(pipeline, |pipeline| {
            // SAFETY: a pipeline of this device's, never bound.
            unsafe { device.destroy_pipeline(pipeline, None) };
        });
        let sizes = [(texture, textures), (image, images)].map(|(ty, count)| {
            vk::DescriptorPoolSize::default()
                .ty(ty)
                .descriptor_count((count * pending) as u32)
        });
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(pending as u32)
            .pool_sizes(&sizes);
        // SAFETY: a well-formed create info on this live device.
        let pool = unsafe { device.create_descriptor_pool(&info, None) }
            .map_err(|error| format!("vkCreateDescriptorPool failed with {error:?}"))?;
        let pool = gpu::Guard::new(pool, |pool| {
            // SAFETY: a pool of this device's; its sets go with it.
            unsafe { device.destroy_descriptor_pool(pool, None) };
        });
        let allocate = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(*pool)
            .set_layouts(&set_layouts);
        // SAFETY: the pool was sized for exactly these sets.
        let sets = unsafe { device.allocate_descriptor_sets(&allocate) }
            .map_err(|error| format!("vkAllocateDescriptorSets failed with {error:?}"))?;
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        // SAFETY: a well-formed create info on this live device.
        let sampler = unsafe { device.create_sampler(&info, None) }
            .map_err(|error| format!("vkCreateSampler failed with {error:?}"))?;
        Ok(Self {
            gpu,
            textures,
            sampler,
            pipeline_layout: pipeline_layout.take(),
            pipeline: pipeline.take(),
            pool: pool.take(),
            sets,
            recorded: AtomicUsize::new(0),
        })
    }

    /// # Safety
    ///
    /// Recording into `command_buffer`, with fewer earlier recordings of
    /// this pass still pending than it was made for; every view is live and
    /// of an image in `GENERAL`.
    unsafe fn record(
        &self,
        command_buffer: vk::CommandBuffer,
        views: &[vk::ImageView],
        push: &[f32],
        (width, height): (u32, u32),
    ) {
        let set = self.sets[self.recorded.fetch_add(1, Ordering::Relaxed) % self.sets.len()];
        let infos: Vec<_> = views
            .iter()
            .map(|&view| {
                [vk::DescriptorImageInfo::default()
                    .sampler(self.sampler)
                    .image_view(view)
                    .image_layout(vk::ImageLayout::GENERAL)]
            })
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(at, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(at as u32)
                    .descriptor_type(if at < self.textures {
                        vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                    } else {
                        vk::DescriptorType::STORAGE_IMAGE
                    })
                    .image_info(info)
            })
            .collect();
        let bytes: Vec<u8> = push.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let compute = vk::PipelineBindPoint::COMPUTE;
        let device = &self.gpu.device;
        // SAFETY: as the caller promises.
        unsafe {
            device.update_descriptor_sets(&writes, &[]);
            device.cmd_bind_pipeline(command_buffer, compute, self.pipeline);
            device.cmd_bind_descriptor_sets(
                command_buffer,
                compute,
                self.pipeline_layout,
                0,
                &[set],
                &[],
            );
            device.cmd_push_constants(
                command_buffer,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &bytes,
            );
            device.cmd_dispatch(
                command_buffer,
                width.div_ceil(GROUP),
                height.div_ceil(GROUP),
                1,
            );
        }
    }
}

impl Drop for Pass {
    /// No work using the pass is pending.
    fn drop(&mut self) {
        let device = &self.gpu.device;
        // SAFETY: objects of this device's that no pending work refers to.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_sampler(self.sampler, None);
        }
    }
}

pub(super) struct Trust {
    judge: Pass,
    settle: Pass,
}

impl Trust {
    /// `pending` frames may wait for the GPU at once.
    pub(super) fn new(gpu: &'static Gpu, pending: usize) -> Result<Self, String> {
        let trust = include_bytes!("trust.spv");
        let settle = include_bytes!("settle.spv");
        Ok(Self {
            judge: Pass::new(gpu, trust, "rosemary_dlss_trust", (3, 2), 6, pending)?,
            settle: Pass::new(gpu, settle, "rosemary_dlss_settle", (3, 1), 6, pending)?,
        })
    }

    /// Pick each pixel's motion into `motion`, and how far to distrust its
    /// history into `distrust`. `shift` is how much further aside the last
    /// frame was drawn than this one.
    ///
    /// # Safety
    ///
    /// As [`Pass::record`].
    pub(super) unsafe fn judge(
        &self,
        command_buffer: vk::CommandBuffer,
        [color, previous, camera, motion, distrust]: [vk::ImageView; 5],
        shift: [f32; 2],
        size: (u32, u32),
    ) {
        let views = [color, previous, camera, motion, distrust];
        let push = [
            size.0 as f32,
            size.1 as f32,
            shift[0],
            shift[1],
            DISTRUSTED[0],
            DISTRUSTED[1],
        ];
        // SAFETY: as the caller promises.
        unsafe { self.judge.record(command_buffer, &views, &push, size) };
    }

    /// Put DLSS's picture, of `whole` size, together with `color`, drawn
    /// `aside` at `size`, where its history is distrusted.
    ///
    /// # Safety
    ///
    /// As [`Pass::record`].
    pub(super) unsafe fn settle(
        &self,
        command_buffer: vk::CommandBuffer,
        [made, color, distrust, settled]: [vk::ImageView; 4],
        aside: [f32; 2],
        size: (u32, u32),
        whole: (u32, u32),
    ) {
        let views = [made, color, distrust, settled];
        let push = [
            size.0 as f32,
            size.1 as f32,
            whole.0 as f32,
            whole.1 as f32,
            aside[0],
            aside[1],
        ];
        // SAFETY: as the caller promises.
        unsafe { self.settle.record(command_buffer, &views, &push, whole) };
    }
}

#[cfg(test)]
mod tests {
    /// The shaders are built by hand: a source edited without its binary
    /// would go unnoticed otherwise, so both are at least well formed.
    #[test]
    fn the_shaders_are_spirv() {
        for code in [
            &include_bytes!("trust.spv")[..],
            &include_bytes!("settle.spv")[..],
        ] {
            assert!(ash::util::read_spv(&mut std::io::Cursor::new(code)).is_ok());
        }
    }
}
