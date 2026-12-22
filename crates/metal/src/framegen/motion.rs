//! Motion vectors for frame generation: per pixel, how far in pixels its
//! surface was in the previous frame, from the depth and the two cameras.
//! Things that move by themselves are left to the generator's own optical
//! flow.

use ash::vk;
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use rspirv::spirv;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::Matrix;
use crate::gpu::{self, Gpu};

/// Two floats per pixel, the motion vector format the bridge is given.
pub(super) const FORMAT: vk::Format = vk::Format::R32G32_SFLOAT;

/// The shader's workgroup edge.
const GROUP: u32 = 8;

/// The shader's push constants: the rows of the current-to-previous clip
/// matrix it needs, and the frame's size.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub x_row: [f32; 4],
    pub y_row: [f32; 4],
    pub w_row: [f32; 4],
    pub width: u32,
    pub height: u32,
}

impl Shape {
    pub(super) fn new(clip_to_prev: &Matrix, width: u32, height: u32) -> Self {
        let row = |r: usize| clip_to_prev[r].map(|v| v as f32);
        Self {
            x_row: row(0),
            y_row: row(1),
            w_row: row(3),
            width,
            height,
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let floats = self.x_row.iter().chain(&self.y_row).chain(&self.w_row);
        floats
            .flat_map(|v| v.to_ne_bytes())
            .chain(self.width.to_ne_bytes())
            .chain(self.height.to_ne_bytes())
            .collect()
    }
}

pub(super) struct Motion {
    gpu: &'static Gpu,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    /// One for each recording that may be pending, used in turn.
    sets: Vec<vk::DescriptorSet>,
    recorded: AtomicUsize,
}

impl Motion {
    /// `pending` recordings may wait for the GPU at once.
    pub(super) fn new(gpu: &'static Gpu, pending: usize) -> Result<Self, String> {
        let device = &gpu.device;
        let set_layout = gpu.descriptor_set_layout(
            &[
                (0, vk::DescriptorType::SAMPLED_IMAGE),
                (1, vk::DescriptorType::STORAGE_IMAGE),
            ],
            vk::ShaderStageFlags::COMPUTE,
            false,
        )?;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(std::mem::size_of::<Shape>() as u32)];
        let set_layouts = vec![set_layout; pending];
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
        let module = gpu.create_shader_module(&shader(), "rosemary_frame_motion")?;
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
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(pending as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(pending as u32),
        ];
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
        Ok(Self {
            gpu,
            pipeline_layout: pipeline_layout.take(),
            pipeline: pipeline.take(),
            pool: pool.take(),
            sets,
            recorded: AtomicUsize::new(0),
        })
    }

    /// Record the vectors from `depth` into `motion`.
    ///
    /// # Safety
    ///
    /// Recording into `command_buffer`, with fewer earlier recordings of this
    /// pass still pending than it was made for; `depth` is in `SHADER_READ_ONLY_OPTIMAL` and
    /// `motion`, a [`FORMAT`] storage image, in `GENERAL`, both written
    /// before by work this recording is ordered after.
    pub(super) unsafe fn record(
        &self,
        command_buffer: vk::CommandBuffer,
        depth: vk::ImageView,
        motion: vk::ImageView,
        shape: Shape,
    ) {
        let set = self.sets[self.recorded.fetch_add(1, Ordering::Relaxed) % self.sets.len()];
        let depth = [vk::DescriptorImageInfo::default()
            .image_view(depth)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let motion = [vk::DescriptorImageInfo::default()
            .image_view(motion)
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&depth),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&motion),
        ];
        let device = &self.gpu.device;
        // SAFETY: as the caller promises.
        unsafe {
            device.update_descriptor_sets(&writes, &[]);
            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline,
            );
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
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
                &shape.bytes(),
            );
            device.cmd_dispatch(
                command_buffer,
                shape.width.div_ceil(GROUP),
                shape.height.div_ceil(GROUP),
                1,
            );
        }
    }
}

impl Drop for Motion {
    /// No work using the pass is pending.
    fn drop(&mut self) {
        let device = &self.gpu.device;
        // SAFETY: objects of this device's that no pending work refers to.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
        }
    }
}

/// The pass, as SPIR-V. In GLSL:
///
/// ```glsl
/// layout(local_size_x = 8, local_size_y = 8) in;
/// layout(binding = 0) uniform texture2D depth;
/// layout(binding = 1, rg32f) writeonly uniform image2D motion;
/// layout(push_constant) uniform Shape { vec4 x_row, y_row, w_row; uint width, height; };
/// void main() {
///     uvec2 id = gl_GlobalInvocationID.xy;
///     if (id.x < width && id.y < height) {
///         vec2 size = vec2(width, height);
///         vec2 centre = vec2(id) + 0.5;
///         vec4 clip = vec4(centre.x / size.x * 2.0 - 1.0, 1.0 - centre.y / size.y * 2.0,
///                          texelFetch(depth, ivec2(id), 0).r, 1.0);
///         float w = dot(w_row, clip);
///         // Behind the previous camera there is nowhere to point at.
///         bool ahead = w > 0.0;
///         float safe = ahead ? w : 1.0;
///         vec2 before = vec2(dot(x_row, clip), dot(y_row, clip)) / safe;
///         vec2 moved = vec2((before.x + 1.0) * 0.5 * size.x, (1.0 - before.y) * 0.5 * size.y) - centre;
///         imageStore(motion, ivec2(id), vec4(ahead ? moved : vec2(0.0), 0.0, 0.0));
///     }
/// }
/// ```
///
/// Built here rather than compiled, so that the build needs no shader
/// toolchain; it cannot fail on its own input.
fn shader() -> Vec<u32> {
    build_shader().expect("the motion shader is well formed")
}

fn build_shader() -> Result<Vec<u32>, rspirv::dr::Error> {
    use spirv::{Decoration, StorageClass};
    let mut b = Builder::new();
    b.set_version(1, 0);
    b.capability(spirv::Capability::Shader);
    b.capability(spirv::Capability::StorageImageExtendedFormats);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);

    let void = b.type_void();
    let boolean = b.type_bool();
    let uint = b.type_int(32, 0);
    let int = b.type_int(32, 1);
    let float = b.type_float(32, None);
    let uvec3 = b.type_vector(uint, 3);
    let uvec2 = b.type_vector(uint, 2);
    let ivec2 = b.type_vector(int, 2);
    let vec4 = b.type_vector(float, 4);
    let sampled = b.type_image(
        float,
        spirv::Dim::Dim2D,
        0,
        0,
        0,
        1,
        spirv::ImageFormat::Unknown,
        None,
    );
    let storage = b.type_image(
        float,
        spirv::Dim::Dim2D,
        0,
        0,
        0,
        2,
        spirv::ImageFormat::Rg32f,
        None,
    );
    let sampled_pointer = b.type_pointer(None, StorageClass::UniformConstant, sampled);
    let storage_pointer = b.type_pointer(None, StorageClass::UniformConstant, storage);
    let depth = b.variable(sampled_pointer, None, StorageClass::UniformConstant, None);
    let motion = b.variable(storage_pointer, None, StorageClass::UniformConstant, None);
    for (variable, binding) in [(depth, 0), (motion, 1)] {
        b.decorate(
            variable,
            Decoration::DescriptorSet,
            [Operand::LiteralBit32(0)],
        );
        b.decorate(
            variable,
            Decoration::Binding,
            [Operand::LiteralBit32(binding)],
        );
    }
    b.decorate(motion, Decoration::NonReadable, []);

    let shape = b.type_struct([vec4, vec4, vec4, uint, uint]);
    b.decorate(shape, Decoration::Block, []);
    for (member, offset) in [(0, 0), (1, 16), (2, 32), (3, 48), (4, 52)] {
        b.member_decorate(
            shape,
            member,
            Decoration::Offset,
            [Operand::LiteralBit32(offset)],
        );
    }
    let shape_pointer = b.type_pointer(None, StorageClass::PushConstant, shape);
    let shape = b.variable(shape_pointer, None, StorageClass::PushConstant, None);
    let vec4_constant_pointer = b.type_pointer(None, StorageClass::PushConstant, vec4);
    let uint_constant_pointer = b.type_pointer(None, StorageClass::PushConstant, uint);

    let id_pointer = b.type_pointer(None, StorageClass::Input, uvec3);
    let id = b.variable(id_pointer, None, StorageClass::Input, None);
    b.decorate(
        id,
        Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::GlobalInvocationId)],
    );

    let zero_int = b.constant_bit32(int, 0);
    let zero = b.constant_bit32(float, 0f32.to_bits());
    let half = b.constant_bit32(float, 0.5f32.to_bits());
    let one = b.constant_bit32(float, 1f32.to_bits());
    let two = b.constant_bit32(float, 2f32.to_bits());

    let function = b.type_function(void, []);
    let main = b.begin_function(void, None, spirv::FunctionControl::NONE, function)?;
    b.begin_block(None)?;
    let member = |b: &mut Builder, at: u32, pointer: u32, ty: u32| {
        let at = b.constant_bit32(int, at);
        let address = b.access_chain(pointer, None, shape, [at])?;
        b.load(ty, None, address, None, [])
    };
    let x_row = member(&mut b, 0, vec4_constant_pointer, vec4)?;
    let y_row = member(&mut b, 1, vec4_constant_pointer, vec4)?;
    let w_row = member(&mut b, 2, vec4_constant_pointer, vec4)?;
    let width = member(&mut b, 3, uint_constant_pointer, uint)?;
    let height = member(&mut b, 4, uint_constant_pointer, uint)?;
    let global = b.load(uvec3, None, id, None, [])?;
    let x = b.composite_extract(uint, None, global, [0])?;
    let y = b.composite_extract(uint, None, global, [1])?;
    let inside_x = b.u_less_than(boolean, None, x, width)?;
    let inside_y = b.u_less_than(boolean, None, y, height)?;
    let inside = b.logical_and(boolean, None, inside_x, inside_y)?;
    let body = b.id();
    let merge = b.id();
    b.selection_merge(merge, spirv::SelectionControl::NONE)?;
    b.branch_conditional(inside, body, merge, [])?;

    b.begin_block(Some(body))?;
    let at = b.composite_construct(uvec2, None, [x, y])?;
    let at = b.bitcast(ivec2, None, at)?;
    let loaded = b.load(sampled, None, depth, None, [])?;
    let texel = b.image_fetch(
        vec4,
        None,
        loaded,
        at,
        Some(spirv::ImageOperands::LOD),
        [Operand::IdRef(zero_int)],
    )?;
    let z = b.composite_extract(float, None, texel, [0])?;
    let size_x = b.convert_u_to_f(float, None, width)?;
    let size_y = b.convert_u_to_f(float, None, height)?;
    let centre_x = b.convert_u_to_f(float, None, x)?;
    let centre_x = b.f_add(float, None, centre_x, half)?;
    let centre_y = b.convert_u_to_f(float, None, y)?;
    let centre_y = b.f_add(float, None, centre_y, half)?;
    let ndc_x = b.f_div(float, None, centre_x, size_x)?;
    let ndc_x = b.f_mul(float, None, ndc_x, two)?;
    let ndc_x = b.f_sub(float, None, ndc_x, one)?;
    let ndc_y = b.f_div(float, None, centre_y, size_y)?;
    let ndc_y = b.f_mul(float, None, ndc_y, two)?;
    let ndc_y = b.f_sub(float, None, one, ndc_y)?;
    let clip = b.composite_construct(vec4, None, [ndc_x, ndc_y, z, one])?;
    let w = b.dot(float, None, w_row, clip)?;
    let ahead = b.f_ord_greater_than(boolean, None, w, zero)?;
    let safe = b.select(float, None, ahead, w, one)?;
    let before_x = b.dot(float, None, x_row, clip)?;
    let before_x = b.f_div(float, None, before_x, safe)?;
    let before_y = b.dot(float, None, y_row, clip)?;
    let before_y = b.f_div(float, None, before_y, safe)?;
    let moved_x = b.f_add(float, None, before_x, one)?;
    let moved_x = b.f_mul(float, None, moved_x, half)?;
    let moved_x = b.f_mul(float, None, moved_x, size_x)?;
    let moved_x = b.f_sub(float, None, moved_x, centre_x)?;
    let moved_y = b.f_sub(float, None, one, before_y)?;
    let moved_y = b.f_mul(float, None, moved_y, half)?;
    let moved_y = b.f_mul(float, None, moved_y, size_y)?;
    let moved_y = b.f_sub(float, None, moved_y, centre_y)?;
    let moved_x = b.select(float, None, ahead, moved_x, zero)?;
    let moved_y = b.select(float, None, ahead, moved_y, zero)?;
    let value = b.composite_construct(vec4, None, [moved_x, moved_y, zero, zero])?;
    let stored = b.load(storage, None, motion, None, [])?;
    b.image_write(stored, at, value, None, [])?;
    b.branch(merge)?;

    b.begin_block(Some(merge))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", [id]);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [GROUP, GROUP, 1]);
    Ok(b.module().assemble())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_motion_shader_is_one_compute_entry_point() {
        let words = shader();
        let module = rspirv::dr::load_words(&words).expect("SPIR-V that loads back");
        assert_eq!(module.entry_points.len(), 1);
        assert_eq!(words[0], spirv::MAGIC_NUMBER);
    }

    #[test]
    fn a_shape_is_laid_out_as_the_shader_reads_it() {
        let shape = Shape {
            x_row: [1.0, 0.0, 0.0, 0.0],
            y_row: [0.0, 1.0, 0.0, 0.0],
            w_row: [0.0, 0.0, 0.0, 3.0],
            width: 7,
            height: 9,
        };
        let bytes = shape.bytes();
        assert_eq!(bytes.len(), std::mem::size_of::<Shape>());
        assert_eq!(&bytes[44..48], &3f32.to_ne_bytes());
        assert_eq!(&bytes[48..52], &7u32.to_ne_bytes());
        assert_eq!(&bytes[52..56], &9u32.to_ne_bytes());
    }
}
