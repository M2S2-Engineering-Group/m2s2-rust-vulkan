// Command pool/buffer management, synchronization, and the render loop. See
// specs/002-command-buffers-and-render-loop.md for the full design -- especially the "dynamic
// rendering gap" section, since this is the one part of the render loop that can't be a
// straight port of vulkan-tutorial.com's render-pass-based version.

use super::light::{DirectionalLight, Light, PointLight};
use super::mesh::{self, StoredMesh};
use super::scene::Object;
use super::shadow::{DirectionalShadow, ShadowResources};
use super::text::{TextRenderer, TextVertex};
use super::texture::resolve_texture_set;
use crate::error::{Result, VulkanError};
use crate::renderer::depth::DepthResources;
use crate::renderer::device::VulkanDevice;
use crate::renderer::instance_buffer::InstanceBuffer;
use crate::renderer::pipeline::{GraphicsPipeline, InstanceData};
use crate::renderer::swapchain::VulkanSwapchain;
use crate::renderer::uniform::{CameraUniforms, Uniforms};
use ash::vk;

pub const FRAMES_IN_FLIGHT: usize = 2;

/// Result of one `draw_frame`: whether it rendered normally or the swapchain went out of date (the
/// window resized) and the caller should recreate it.
pub enum FrameOutcome {
    Rendered,
    SwapchainOutOfDate { submitted: bool },
}

impl FrameOutcome {
    pub(super) fn submitted(&self) -> bool {
        matches!(
            self,
            Self::Rendered | Self::SwapchainOutOfDate { submitted: true }
        )
    }
}

pub struct FrameContext {
    command_pool: vk::CommandPool,
    command_buffers: [vk::CommandBuffer; FRAMES_IN_FLIGHT],
    image_available_semaphores: [vk::Semaphore; FRAMES_IN_FLIGHT],
    // One render-finished semaphore PER SWAPCHAIN IMAGE (not per frame-in-flight): present waits on
    // it with no fence to report when it's consumed, so a per-frame semaphore could be reused while
    // a prior present still references it (validation flags this). Indexed by acquired image index;
    // recreated when the image count changes on swapchain recreate.
    render_finished_semaphores: Vec<vk::Semaphore>,
    in_flight_fences: [vk::Fence; FRAMES_IN_FLIGHT],
    current_frame: usize,
    device: ash::Device, // cloned handle, kept only so Drop can destroy the fields above
}

impl FrameContext {
    pub fn new(device: &VulkanDevice, image_count: usize) -> Result<Self> {
        let dev = &device.device;

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(device.graphics_queue_family)
            // RESET_COMMAND_BUFFER lets draw_frame reset one buffer per frame instead of the pool.
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe {
            dev.create_command_pool(&pool_info, None)
                .map_err(VulkanError::from)?
        };

        let mut context = Self {
            command_pool,
            command_buffers: [vk::CommandBuffer::null(); FRAMES_IN_FLIGHT],
            image_available_semaphores: [vk::Semaphore::null(); FRAMES_IN_FLIGHT],
            render_finished_semaphores: Vec::new(),
            in_flight_fences: [vk::Fence::null(); FRAMES_IN_FLIGHT],
            current_frame: 0,
            device: dev.clone(),
        };
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(FRAMES_IN_FLIGHT as u32);
        context.command_buffers = unsafe {
            dev.allocate_command_buffers(&alloc_info)
                .map_err(VulkanError::from)?
        }
        .try_into()
        .expect("allocate_command_buffers returns FRAMES_IN_FLIGHT buffers");

        let semaphore_info = vk::SemaphoreCreateInfo::default();
        // Created SIGNALED so the very first wait_for_fences (before any submit) returns
        // immediately instead of deadlocking.
        let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);

        for i in 0..FRAMES_IN_FLIGHT {
            unsafe {
                context.image_available_semaphores[i] = dev
                    .create_semaphore(&semaphore_info, None)
                    .map_err(VulkanError::from)?;
                context.in_flight_fences[i] = dev
                    .create_fence(&fence_info, None)
                    .map_err(VulkanError::from)?;
            }
        }
        // render-finished is per swapchain image (see the field comment).
        context.render_finished_semaphores = Self::create_present_semaphores(dev, image_count)?;

        Ok(context)
    }

    fn create_present_semaphores(dev: &ash::Device, count: usize) -> Result<Vec<vk::Semaphore>> {
        let info = vk::SemaphoreCreateInfo::default();
        super::cleanup::collect_resources(
            0..count,
            |_| unsafe { dev.create_semaphore(&info, None).map_err(VulkanError::from) },
            |semaphore| unsafe { dev.destroy_semaphore(semaphore, None) },
        )
    }

    /// Recreate the per-swapchain-image render-finished semaphores — the image count can change on a
    /// swapchain recreate. The caller must have waited for the device to be idle.
    pub(crate) fn recreate_present_semaphores(
        &mut self,
        device: &VulkanDevice,
        image_count: usize,
    ) -> Result<()> {
        let replacement = Self::create_present_semaphores(&device.device, image_count)?;
        for semaphore in std::mem::replace(&mut self.render_finished_semaphores, replacement) {
            unsafe { device.device.destroy_semaphore(semaphore, None) };
        }
        Ok(())
    }

    /// Runs one full frame against `swapchain`, using `pipeline` to draw. See
    /// specs/002's "Per-frame protocol" and "Recording sequence" sections.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_frame(
        &mut self,
        device: &VulkanDevice,
        pipeline: &GraphicsPipeline,
        transparent_pipeline: &GraphicsPipeline,
        swapchain: &VulkanSwapchain,
        depth: &DepthResources,
        uniforms: &mut Uniforms,
        camera: &CameraUniforms,
        light: &mut Light,
        directional_light: &DirectionalLight,
        point_lights: &[PointLight],
        instance_buffer: &mut InstanceBuffer,
        objects: &[Object],
        visible: Option<&[bool]>,
        owner: u64,
        meshes: &[StoredMesh],
        texture_sets: &[vk::DescriptorSet],
        white_set: vk::DescriptorSet,
        mut shadow: Option<&mut ShadowResources>,
        shadow_pipeline: Option<&GraphicsPipeline>,
        shadow_config: Option<DirectionalShadow>,
        mut text: Option<&mut TextRenderer>,
        text_vertices: &[TextVertex],
    ) -> Result<FrameOutcome> {
        let dev = &device.device;
        let frame = self.current_frame;
        let cmd = self.command_buffers[frame];
        let image_available = self.image_available_semaphores[frame];
        let fence = self.in_flight_fences[frame];
        let mut needs_recreate = false;

        // 1. Wait until this frame slot's previous submission has finished on the GPU. A wait that
        //    cannot confirm completion is unrecoverable — poison the renderer (terminal) rather than
        //    risk reusing resources the GPU may still hold.
        unsafe {
            dev.wait_for_fences(&[fence], true, u64::MAX).map_err(|e| {
                VulkanError::Terminal(format!(
                    "frame fence wait could not confirm completion: {e:?}"
                ))
            })?;
        }

        // 2. Acquire the next swapchain image. image_available is signaled when it's safe to render
        //    into. Out-of-date = the swapchain no longer matches the window: skip this frame and
        //    report it so the renderer recreates. Return BEFORE resetting the fence (it must stay
        //    signaled, or step 1 next time around deadlocks). SUBOPTIMAL still renders but flags a
        //    recreate.
        let image_index = match unsafe {
            swapchain.swapchain_loader.acquire_next_image(
                swapchain.swapchain,
                u64::MAX,
                image_available,
                vk::Fence::null(),
            )
        } {
            Ok((index, suboptimal)) => {
                needs_recreate |= suboptimal;
                index
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                return Ok(FrameOutcome::SwapchainOutOfDate { submitted: false })
            }
            Err(e) => return Err(VulkanError::from(e)),
        };
        // render-finished is per image (see field comment), indexed by the acquired image.
        let render_finished = self.render_finished_semaphores[image_index as usize];

        // 3. Only now that we're committed to submitting, unsignal the fence.
        unsafe {
            dev.reset_fences(&[fence]).map_err(VulkanError::from)?;
        }

        // 3b. Write this frame's camera into its uniform buffer. Safe without extra sync: the buffer is
        //     per-frame-in-flight and step 1's fence wait guarantees the GPU finished the previous
        //     use of this slot.
        // Past the fence reset the fence is unsignaled; any failure now leaves nothing to signal it,
        // so a later frame's wait would hang. Treat every post-reset failure as terminal.
        (|| -> Result<()> {
            uniforms.update(frame, camera)?;
            light.update(frame, directional_light, point_lights)?;
            if let (Some(shadow), Some(config)) = (shadow.as_deref_mut(), shadow_config) {
                shadow.update(frame, config.light_view_proj)?;
            }
            // One InstanceData per object, in input order, so each run emitted by
            // emit_object_draws below can offset into this frame's buffer via firstInstance and
            // cover its own instanceCount of consecutive entries.
            let instances: Vec<InstanceData> = objects
                .iter()
                .map(|object| {
                    InstanceData::from((
                        object.model,
                        object.material.base_color,
                        object.material.specular.color,
                        object.material.specular.shininess,
                        object.material.emissive,
                    ))
                })
                .collect();
            instance_buffer.write(frame, &instances)?;
            if let Some(text) = text.as_deref_mut() {
                text.update(frame, text_vertices)?;
            }
            Ok(())
        })()
        .map_err(|e| {
            VulkanError::Terminal(format!("frame update failed after fence reset: {e}"))
        })?;

        // 4. Record the command buffer.
        self.record(
            dev,
            cmd,
            pipeline,
            transparent_pipeline,
            swapchain,
            depth,
            uniforms.descriptor_set(frame),
            light.descriptor_set(frame),
            instance_buffer.buffer(frame),
            image_index,
            objects,
            visible,
            owner,
            meshes,
            texture_sets,
            white_set,
            shadow.as_deref_mut(),
            shadow_pipeline,
            shadow_config,
            text.as_deref(),
            frame,
            text_vertices.len() as u32,
        )
        .map_err(|e| {
            VulkanError::Terminal(format!("frame recording failed after fence reset: {e}"))
        })?;

        // 5. Submit: wait on image_available at the color-write stage, signal render_finished,
        //    and signal `fence` on completion so step 1 can reclaim this slot next cycle.
        let wait_semaphores = [image_available];
        let wait_stages = [acquire_wait_stage()];
        let command_buffers = [cmd];
        let signal_semaphores = [render_finished];
        let submit_info = vk::SubmitInfo::default()
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&command_buffers)
            .signal_semaphores(&signal_semaphores);
        unsafe {
            dev.queue_submit(device.graphics_queue, &[submit_info], fence)
                .map_err(|e| {
                    VulkanError::Terminal(format!("queue submit failed after fence reset: {e:?}"))
                })?;
        }

        if let Some(shadow) = shadow {
            shadow.mark_used(frame);
        }

        // 6. Present: wait on render_finished so the display engine doesn't show a half-drawn
        //    image. Out-of-date/suboptimal flags a recreate (the renderer handles it next frame).
        let swapchains = [swapchain.swapchain];
        let image_indices = [image_index];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&signal_semaphores)
            .swapchains(&swapchains)
            .image_indices(&image_indices);
        match unsafe {
            swapchain
                .swapchain_loader
                .queue_present(device.present_queue, &present_info)
        } {
            Ok(suboptimal) => needs_recreate |= suboptimal,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::SUBOPTIMAL_KHR) => {
                needs_recreate = true;
            }
            Err(e) => return Err(VulkanError::from(e)),
        }

        // 7. Advance to the next frame-in-flight slot.
        self.current_frame = next_frame(frame);

        Ok(if needs_recreate {
            FrameOutcome::SwapchainOutOfDate { submitted: true }
        } else {
            FrameOutcome::Rendered
        })
    }

    /// Records the draw into `cmd` for the acquired `image_index`. With dynamic rendering there are
    /// no subpass dependencies, so the swapchain image's layout transitions are explicit barriers.
    // Command recording genuinely needs all these handles; a mesh-bundle abstraction is a deferred
    // non-goal (specs/003), so allow the arg count rather than introduce one just for clippy.
    #[allow(clippy::too_many_arguments)]
    fn record(
        &self,
        dev: &ash::Device,
        cmd: vk::CommandBuffer,
        pipeline: &GraphicsPipeline,
        transparent_pipeline: &GraphicsPipeline,
        swapchain: &VulkanSwapchain,
        depth: &DepthResources,
        descriptor_set: vk::DescriptorSet,
        light_set: vk::DescriptorSet,
        instance_buffer: vk::Buffer,
        image_index: u32,
        objects: &[Object],
        visible: Option<&[bool]>,
        owner: u64,
        meshes: &[StoredMesh],
        texture_sets: &[vk::DescriptorSet],
        white_set: vk::DescriptorSet,
        mut shadow: Option<&mut ShadowResources>,
        shadow_pipeline: Option<&GraphicsPipeline>,
        shadow_config: Option<DirectionalShadow>,
        text: Option<&TextRenderer>,
        frame: usize,
        text_vertex_count: u32,
    ) -> Result<()> {
        let image = swapchain.images[image_index as usize];
        let image_view = swapchain.image_views[image_index as usize];
        let extent = swapchain.extent;

        unsafe {
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(VulkanError::from)?;
            dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .map_err(VulkanError::from)?;

            if let (Some(shadow), Some(pipeline), Some(config)) =
                (shadow.as_deref_mut(), shadow_pipeline, shadow_config)
            {
                record_shadow_pass(
                    dev,
                    cmd,
                    pipeline,
                    shadow,
                    frame,
                    config,
                    objects,
                    owner,
                    meshes,
                    texture_sets,
                    white_set,
                    instance_buffer,
                );
            }

            // a. UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL before we render into the image.
            let to_color = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(color_subresource_range());
            dev.cmd_pipeline_barrier(
                cmd,
                acquire_wait_stage(),
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_color],
            );

            // Discard contents, but order reuse of the shared depth image after the previous
            // submission's early/late depth accesses (including attachment load/store).
            let to_depth = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(depth.image())
                .subresource_range(depth_subresource_range());
            dev.cmd_pipeline_barrier(
                cmd,
                depth_stages(),
                depth_stages(),
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_depth],
            );

            // b. Begin dynamic rendering into the acquired image view, clearing to dark blue.
            let clear = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.02, 0.02, 0.08, 1.0],
                },
            };
            let color_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(image_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear);
            let color_attachments = [color_attachment];
            // Depth attachment: clear to the far plane (1.0) each frame; don't store (nothing reads
            // depth after the pass).
            let depth_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(depth.view())
                .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                });
            let rendering_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .layer_count(1)
                .color_attachments(&color_attachments)
                .depth_attachment(&depth_attachment);
            dev.cmd_begin_rendering(cmd, &rendering_info);

            // c. Bind the pipeline and the per-frame camera (set = 0) and light (set = 2) descriptor
            //    sets. Both are frame-global; the per-object texture (set = 1) binds in the draw loop.
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline.pipeline);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline.pipeline_layout,
                0,
                &[descriptor_set],
                &[],
            );
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline.pipeline_layout,
                2,
                &[light_set],
                &[],
            );

            if let Some(shadow) = shadow {
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipeline.pipeline_layout,
                    3,
                    &[shadow.descriptor_set(frame)],
                    &[],
                );
            }

            // d. Viewport + scissor are dynamic (spec 001), so they must be set every recording.
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: extent.width as f32,
                height: extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            dev.cmd_set_viewport(cmd, 0, &[viewport]);
            let scissor = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            };
            dev.cmd_set_scissor(cmd, 0, &[scissor]);

            // e. Bind the per-frame instance buffer once, then each object's own mesh and texture,
            //    then draw the indexed geometry with that object's firstInstance offset into it.
            //    Spec 026: split by `Object::transparent` into two masked passes over the SAME
            //    `emit_object_draws` (spec 022's existing masked-run mechanism, reused rather than
            //    duplicated) -- the opaque pipeline draws every non-transparent visible object
            //    first, then the transparent pipeline (depth-tested, not depth-writing, blended)
            //    draws every transparent visible object. `first_instance` in both passes indexes
            //    into the original, unfiltered `objects` slice.
            let (opaque_mask, transparent_mask) = opaque_and_transparent_masks(objects, visible);
            emit_object_draws(
                objects,
                Some(&opaque_mask),
                owner,
                meshes,
                texture_sets,
                white_set,
                instance_buffer,
                |command| match command {
                    ObjectCommand::BindInstanceBuffer(buffer) => {
                        dev.cmd_bind_vertex_buffers(cmd, 1, &[buffer], &[0]);
                    }
                    ObjectCommand::BindMesh(vertex_buffer, index_buffer) => {
                        dev.cmd_bind_vertex_buffers(cmd, 0, &[vertex_buffer], &[0]);
                        dev.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT16);
                    }
                    ObjectCommand::BindTexture(set) => dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        pipeline.pipeline_layout,
                        1,
                        &[set],
                        &[],
                    ),
                    ObjectCommand::DrawIndexed {
                        index_count,
                        instance_count,
                        first_instance,
                    } => {
                        dev.cmd_draw_indexed(
                            cmd,
                            index_count,
                            instance_count,
                            0,
                            0,
                            first_instance,
                        );
                    }
                },
            );
            // Pipeline layouts are Vulkan-compatible between the opaque/transparent variants (same
            // set layouts and push-constant ranges), so rebinding the pipeline here needs no
            // re-bind of set 0/2/(3) -- only the per-draw-run set 1 (texture) below, same as above.
            dev.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                transparent_pipeline.pipeline,
            );
            emit_object_draws(
                objects,
                Some(&transparent_mask),
                owner,
                meshes,
                texture_sets,
                white_set,
                instance_buffer,
                |command| match command {
                    ObjectCommand::BindInstanceBuffer(buffer) => {
                        dev.cmd_bind_vertex_buffers(cmd, 1, &[buffer], &[0]);
                    }
                    ObjectCommand::BindMesh(vertex_buffer, index_buffer) => {
                        dev.cmd_bind_vertex_buffers(cmd, 0, &[vertex_buffer], &[0]);
                        dev.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT16);
                    }
                    ObjectCommand::BindTexture(set) => dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        transparent_pipeline.pipeline_layout,
                        1,
                        &[set],
                        &[],
                    ),
                    ObjectCommand::DrawIndexed {
                        index_count,
                        instance_count,
                        first_instance,
                    } => {
                        dev.cmd_draw_indexed(
                            cmd,
                            index_count,
                            instance_count,
                            0,
                            0,
                            first_instance,
                        );
                    }
                },
            );

            if let Some(text) = text {
                text.record(dev, cmd, frame, text_vertex_count);
            }

            // f. End rendering.
            dev.cmd_end_rendering(cmd);

            // g. COLOR_ATTACHMENT_OPTIMAL -> PRESENT_SRC_KHR so the display engine can show it.
            let to_present = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::empty())
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(color_subresource_range());
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_present],
            );

            dev.end_command_buffer(cmd).map_err(VulkanError::from)?;
        }

        Ok(())
    }
}

// One emission path for Vulkan recording and CPU tests; no per-frame command list allocation.
pub(super) enum ObjectCommand {
    BindInstanceBuffer(vk::Buffer),
    BindMesh(vk::Buffer, vk::Buffer),
    BindTexture(vk::DescriptorSet),
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_instance: u32,
    },
}

/// Record the depth pass using the scene's validated draw plan, including texture identities
/// for identical instance batching. The caller uploads this slot only after confirmed completion.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_shadow_pass(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    pipeline: &GraphicsPipeline,
    shadow: &mut ShadowResources,
    frame: usize,
    config: DirectionalShadow,
    objects: &[Object],
    owner: u64,
    meshes: &[StoredMesh],
    texture_sets: &[vk::DescriptorSet],
    white_set: vk::DescriptorSet,
    instance_buffer: vk::Buffer,
) -> usize {
    let (src_stage, to_attachment) =
        shadow_attachment_barrier(shadow.image(frame), shadow.was_used(frame));
    let extent = vk::Extent2D {
        width: config.resolution,
        height: config.resolution,
    };
    let area = vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent,
    };
    let mut draws = 0;
    unsafe {
        dev.cmd_pipeline_barrier(
            cmd,
            src_stage,
            depth_stages(),
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_attachment],
        );
        let attachment = vk::RenderingAttachmentInfo::default()
            .image_view(shadow.view(frame))
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            });
        let rendering = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .depth_attachment(&attachment);
        dev.cmd_begin_rendering(cmd, &rendering);
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline.pipeline);
        dev.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            pipeline.pipeline_layout,
            0,
            &[shadow.descriptor_set(frame)],
            &[],
        );
        dev.cmd_set_viewport(
            cmd,
            0,
            &[vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: extent.width as f32,
                height: extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }],
        );
        dev.cmd_set_scissor(cmd, 0, &[area]);
        dev.cmd_set_depth_bias(cmd, config.constant_bias, 0.0, config.slope_bias);
        // `visible: None` -- the shadow pass always draws the full scene, never the
        // camera-frustum-filtered subset: the light's frustum differs from the camera's, so an
        // object outside the camera's view can still cast a visible shadow (spec 022).
        emit_object_draws(
            objects,
            None,
            owner,
            meshes,
            texture_sets,
            white_set,
            instance_buffer,
            |command| match command {
                ObjectCommand::BindInstanceBuffer(buffer) => {
                    dev.cmd_bind_vertex_buffers(cmd, 1, &[buffer], &[0])
                }
                ObjectCommand::BindMesh(vertex, index) => {
                    dev.cmd_bind_vertex_buffers(cmd, 0, &[vertex], &[0]);
                    dev.cmd_bind_index_buffer(cmd, index, 0, vk::IndexType::UINT16);
                }
                ObjectCommand::BindTexture(_) => {}
                ObjectCommand::DrawIndexed {
                    index_count,
                    instance_count,
                    first_instance,
                } => {
                    dev.cmd_draw_indexed(cmd, index_count, instance_count, 0, 0, first_instance);
                    draws += 1;
                }
            },
        );
        dev.cmd_end_rendering(cmd);
        dev.cmd_pipeline_barrier(
            cmd,
            depth_stages(),
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[shadow_sampling_barrier(shadow.image(frame))],
        );
    }
    draws
}

fn shadow_attachment_barrier(
    image: vk::Image,
    used: bool,
) -> (vk::PipelineStageFlags, vk::ImageMemoryBarrier<'static>) {
    let (stage, access, layout) = if used {
        (
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::AccessFlags::SHADER_READ,
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        )
    } else {
        (
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::AccessFlags::empty(),
            vk::ImageLayout::UNDEFINED,
        )
    };
    (
        stage,
        vk::ImageMemoryBarrier::default()
            .src_access_mask(access)
            .dst_access_mask(
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )
            .old_layout(layout)
            .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(depth_subresource_range()),
    )
}

fn shadow_sampling_barrier(image: vk::Image) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ)
        .old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
        .new_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(depth_subresource_range())
}

/// Emit the per-frame instance-buffer bind, then one bind-mesh/bind-texture/draw-indexed sequence
/// per contiguous RUN of objects that share a resolved `(MeshId, resolved-texture-identity)` key —
/// not one per object. `object.mesh`/`object.texture` are resolved here via
/// `mesh::resolve_mesh`/`resolve_texture_set` — both `.expect`-able because the caller
/// (`render_objects_with_text`'s up-front validation pass) already proved every object's handles
/// resolve against `owner`/`meshes`/`texture_sets` before any of this runs.
///
/// The batch key's texture half is the RESOLVED `vk::DescriptorSet` (what `resolve_texture_set`
/// returns), not the raw `Option<TextureId>` the object was described with. This means two objects
/// batch together exactly when they'd bind the identical GPU descriptor set — e.g. two objects with
/// `texture: None` both resolve to `white_set` and merge; an object with `texture: None` and one
/// with `texture: Some(id)` do NOT merge unless `id` happens to resolve to that exact same
/// descriptor set, even if the texture at `id` is itself all-white pixel data. Batching never
/// inspects pixel content — only bound-resource identity — so a visual coincidence (a distinct
/// texture that renders the same color as the white default) can never silently merge two draws
/// that are backed by different GPU resources.
///
/// `instance_buffer` is the SAME buffer for every object this frame (it holds one `InstanceData`
/// per object, written by the caller before recording) — bound once before the per-run loop, not
/// emitted per run, the same way the camera/light descriptor sets are bound once per frame rather
/// than once per object. Each run's draw offsets into it via `first_instance` (the index of the
/// run's first object in `objects`) and covers `instance_count` consecutive instances. Nothing is
/// emitted for an empty `objects` — there is nothing to bind or draw.
/// Splits `objects` into two per-index masks partitioning them by `Object::transparent` (spec
/// 026): `opaque_mask[i]` is true only for a visible, non-transparent object; `transparent_mask[i]`
/// the complement among visible objects. `visible` follows `emit_object_draws`'s own convention --
/// `None` means every object is implicitly visible, matching its internal `is_visible` closure --
/// so the two masks it returns partition exactly the set `emit_object_draws` would otherwise treat
/// as visible. Feeding each mask to `emit_object_draws` in turn reuses its existing masked-run
/// mechanism (spec 022) to draw the opaque pass, then the transparent pass, with every
/// `first_instance` still indexing into the original, unfiltered `objects` slice.
pub(super) fn opaque_and_transparent_masks(
    objects: &[Object],
    visible: Option<&[bool]>,
) -> (Vec<bool>, Vec<bool>) {
    let is_visible = |index: usize| visible.map(|mask| mask[index]).unwrap_or(true);
    let opaque_mask = objects
        .iter()
        .enumerate()
        .map(|(i, object)| is_visible(i) && !object.transparent)
        .collect();
    let transparent_mask = objects
        .iter()
        .enumerate()
        .map(|(i, object)| is_visible(i) && object.transparent)
        .collect();
    (opaque_mask, transparent_mask)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_object_draws(
    objects: &[Object],
    visible: Option<&[bool]>,
    owner: u64,
    meshes: &[StoredMesh],
    texture_sets: &[vk::DescriptorSet],
    white_set: vk::DescriptorSet,
    instance_buffer: vk::Buffer,
    mut emit: impl FnMut(ObjectCommand),
) {
    if objects.is_empty() {
        return;
    }
    emit(ObjectCommand::BindInstanceBuffer(instance_buffer));

    let resolve = |object: &Object| -> (mesh::MeshId, &StoredMesh, vk::DescriptorSet) {
        let resolved = mesh::resolve_mesh(object.mesh, owner, meshes)
            .expect("object handles were validated above, before this point was reached");
        let set = resolve_texture_set(object.material.texture, owner, texture_sets, white_set)
            .expect("object handles were validated above, before this point was reached");
        (object.mesh, resolved, set)
    };
    let is_visible = |index: usize| visible.map(|mask| mask[index]).unwrap_or(true);

    // `run` is the currently open run's (mesh id, mesh, descriptor set, start index), or `None`
    // while scanning past an invisible object with no open run. An invisible object (spec 022)
    // breaks a run exactly like a mesh/texture change would -- Vulkan's instanced draw can't skip
    // a single instance in the middle of one call -- closing whatever run was open without
    // emitting anything for itself. `visible: None` (every caller before spec 022, and the shadow
    // pass, which always draws the full scene) behaves exactly as before: nothing is ever treated
    // as invisible.
    let mut run: Option<(mesh::MeshId, &StoredMesh, vk::DescriptorSet, usize)> = None;
    for (index, object) in objects.iter().enumerate() {
        if !is_visible(index) {
            if let Some((_, mesh, set, start)) = run.take() {
                emit_run(&mut emit, mesh, set, start, index - start);
            }
            continue;
        }
        let (mesh_id, mesh, set) = resolve(object);
        let continues_run = matches!(run, Some((run_mesh_id, _, run_set, _)) if run_mesh_id == mesh_id && run_set == set);
        if !continues_run {
            if let Some((_, prev_mesh, prev_set, start)) = run {
                emit_run(&mut emit, prev_mesh, prev_set, start, index - start);
            }
            run = Some((mesh_id, mesh, set, index));
        }
    }
    if let Some((_, mesh, set, start)) = run {
        emit_run(&mut emit, mesh, set, start, objects.len() - start);
    }
}

/// Emit one run's bind-mesh/bind-texture/draw-indexed sequence: `length` consecutive instances
/// starting at `first_instance`, all drawing `mesh`'s geometry with `set` bound.
fn emit_run(
    emit: &mut impl FnMut(ObjectCommand),
    mesh: &StoredMesh,
    set: vk::DescriptorSet,
    first_instance: usize,
    length: usize,
) {
    emit(ObjectCommand::BindMesh(
        mesh.vertex_buffer.buffer,
        mesh.index_buffer.buffer,
    ));
    emit(ObjectCommand::BindTexture(set));
    emit(ObjectCommand::DrawIndexed {
        index_count: mesh.index_count,
        instance_count: length as u32,
        first_instance: first_instance as u32,
    });
}

// The image transition's source scope must chain with the acquire semaphore wait.
fn acquire_wait_stage() -> vk::PipelineStageFlags {
    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
}

fn depth_stages() -> vk::PipelineStageFlags {
    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
}

fn next_frame(current: usize) -> usize {
    (current + 1) % FRAMES_IN_FLIGHT
}

fn color_subresource_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_mip_level(0)
        .level_count(1)
        .base_array_layer(0)
        .layer_count(1)
}

fn depth_subresource_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::DEPTH)
        .base_mip_level(0)
        .level_count(1)
        .base_array_layer(0)
        .layer_count(1)
}

impl Drop for FrameContext {
    fn drop(&mut self) {
        // Fences, then semaphores, then the command pool (which frees its command buffers
        // implicitly -- no separate free_command_buffers call needed).
        unsafe {
            for &fence in &self.in_flight_fences {
                self.device.destroy_fence(fence, None);
            }
            for &semaphore in &self.image_available_semaphores {
                self.device.destroy_semaphore(semaphore, None);
            }
            for &semaphore in &self.render_finished_semaphores {
                self.device.destroy_semaphore(semaphore, None);
            }
            self.device.destroy_command_pool(self.command_pool, None);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn shadow_barriers_order_first_use_reuse_and_sampling() {
        use super::*;
        for used in [false, true] {
            let (stage, barrier) = shadow_attachment_barrier(vk::Image::null(), used);
            assert_eq!(
                stage,
                if used {
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                } else {
                    vk::PipelineStageFlags::TOP_OF_PIPE
                }
            );
            assert_eq!(
                barrier.src_access_mask,
                if used {
                    vk::AccessFlags::SHADER_READ
                } else {
                    vk::AccessFlags::empty()
                }
            );
            assert_eq!(
                barrier.old_layout,
                if used {
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                } else {
                    vk::ImageLayout::UNDEFINED
                }
            );
            assert_eq!(
                barrier.new_layout,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            );
            assert_eq!(
                barrier.dst_access_mask,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
            );
            assert_eq!(
                barrier.subresource_range.aspect_mask,
                vk::ImageAspectFlags::DEPTH
            );
            assert_eq!(barrier.subresource_range.level_count, 1);
            assert_eq!(barrier.subresource_range.layer_count, 1);
        }
        let barrier = shadow_sampling_barrier(vk::Image::null());
        assert_eq!(
            barrier.src_access_mask,
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
        );
        assert_eq!(barrier.dst_access_mask, vk::AccessFlags::SHADER_READ);
        assert_eq!(
            barrier.old_layout,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            barrier.new_layout,
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        );
    }

    use super::super::buffer::Buffer;
    use super::super::material::Material;
    use super::super::texture::SpecularMaterial;
    use super::*;
    use ash::vk::Handle;

    #[derive(Debug, PartialEq)]
    enum RecordedCommand {
        InstanceBuffer(vk::Buffer),
        Mesh(vk::Buffer, vk::Buffer),
        Bind(vk::DescriptorSet),
        Draw {
            index_count: u32,
            instance_count: u32,
            first_instance: u32,
        },
    }

    fn set(raw: u64) -> vk::DescriptorSet {
        vk::DescriptorSet::from_raw(raw)
    }

    /// A CPU-only `StoredMesh` fixture: `vertex_raw`/`index_raw` become its bind-call handles (so
    /// tests can tell which mesh a `BindMesh` command came from), `index_count` its draw count.
    fn stored_mesh(vertex_raw: u64, index_raw: u64, index_count: u32) -> StoredMesh {
        StoredMesh {
            vertex_buffer: Buffer::test_fixture(vk::Buffer::from_raw(vertex_raw)),
            index_buffer: Buffer::test_fixture(vk::Buffer::from_raw(index_raw)),
            index_count,
            // Bounds are irrelevant to batching -- these tests predate frustum culling (spec 022)
            // and never exercise it.
            bounds: mesh::LocalBounds::Sphere {
                center: crate::math::Vec3::new(0.0, 0.0, 0.0),
                radius: 0.0,
            },
        }
    }

    fn record_objects(
        objects: &[Object],
        owner: u64,
        meshes: &[StoredMesh],
        sets: &[vk::DescriptorSet],
        white: vk::DescriptorSet,
        instance_buffer: vk::Buffer,
        visible: Option<&[bool]>,
    ) -> Vec<RecordedCommand> {
        let mut commands = Vec::new();
        emit_object_draws(
            objects,
            visible,
            owner,
            meshes,
            sets,
            white,
            instance_buffer,
            |command| {
                commands.push(match command {
                    ObjectCommand::BindInstanceBuffer(buffer) => {
                        RecordedCommand::InstanceBuffer(buffer)
                    }
                    ObjectCommand::BindMesh(vertex, index) => RecordedCommand::Mesh(vertex, index),
                    ObjectCommand::BindTexture(s) => RecordedCommand::Bind(s),
                    ObjectCommand::DrawIndexed {
                        index_count,
                        instance_count,
                        first_instance,
                    } => RecordedCommand::Draw {
                        index_count,
                        instance_count,
                        first_instance,
                    },
                })
            },
        );
        commands
    }

    fn instances(raw: u64) -> vk::Buffer {
        vk::Buffer::from_raw(raw)
    }

    #[test]
    fn empty_objects_emit_no_commands() {
        let owner = crate::renderer::handle::next_owner_id();
        assert!(record_objects(
            &[],
            owner,
            &[],
            &[set(0xA0)],
            set(0x10),
            instances(0xC0),
            None
        )
        .is_empty());
    }

    #[test]
    fn interleaved_objects_bind_each_objects_own_mesh_texture_and_model_in_order() {
        let white = set(0x10);
        let sets = [set(0xA0), set(0xB0)];
        let owner = crate::renderer::handle::next_owner_id();
        // Two distinct meshes with different index counts, so a wrong bind/count pairing would be
        // visible in the asserted command sequence below.
        let meshes = [
            stored_mesh(0x1000, 0x1001, 3),
            stored_mesh(0x2000, 0x2001, 6),
        ];
        let mesh_a = mesh::MeshId::new(owner, 0);
        let mesh_b = mesh::MeshId::new(owner, 1);

        let m0 = crate::math::translate(&crate::math::Vec3::new(1.0, 0.0, 0.0));
        let m1 = crate::math::rotate(&crate::math::Vec3::new(0.0, 1.0, 0.0), 0.5);
        let m2 = crate::math::translate(&crate::math::Vec3::new(-1.0, 0.0, 0.0));
        let specular0 = SpecularMaterial::default();
        let specular1 = SpecularMaterial {
            color: crate::math::Vec3::new(1.0, 1.0, 1.0),
            shininess: 64.0,
        };
        let specular2 = SpecularMaterial {
            color: crate::math::Vec3::new(0.5, 0.0, 0.5),
            shininess: 8.0,
        };
        // mesh A, then mesh B, then mesh A again: proves each draw resolves ITS OWN object's mesh
        // rather than reusing whatever the previous object bound.
        let objects = [
            Object {
                mesh: mesh_a,
                model: m0,
                material: Material {
                    texture: None,
                    specular: specular0,
                    ..Default::default()
                },
                transparent: false,
            },
            Object {
                mesh: mesh_b,
                model: m1,
                material: Material {
                    texture: Some(crate::renderer::texture::TextureId::new(owner, 1)),
                    specular: specular1,
                    ..Default::default()
                },
                transparent: false,
            },
            Object {
                mesh: mesh_a,
                model: m2,
                material: Material {
                    texture: None,
                    specular: specular2,
                    ..Default::default()
                },
                transparent: false,
            },
        ];
        let instance_buffer = instances(0xD0);
        assert_eq!(
            record_objects(
                &objects,
                owner,
                &meshes,
                &sets,
                white,
                instance_buffer,
                None
            ),
            vec![
                RecordedCommand::InstanceBuffer(instance_buffer),
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 1,
                    first_instance: 0,
                },
                RecordedCommand::Mesh(
                    meshes[1].vertex_buffer.buffer,
                    meshes[1].index_buffer.buffer
                ),
                RecordedCommand::Bind(sets[1]),
                RecordedCommand::Draw {
                    index_count: 6,
                    instance_count: 1,
                    first_instance: 1,
                },
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 1,
                    first_instance: 2,
                },
            ]
        );
    }

    /// Builds `count` objects all sharing `mesh` and `texture`, with distinct (but otherwise
    /// irrelevant) transforms so each is a genuinely separate object rather than a clone.
    fn objects_sharing(
        mesh: mesh::MeshId,
        texture: Option<crate::renderer::texture::TextureId>,
        count: usize,
    ) -> Vec<Object> {
        (0..count)
            .map(|i| Object {
                mesh,
                model: crate::math::translate(&crate::math::Vec3::new(i as f32, 0.0, 0.0)),
                material: Material {
                    texture,
                    ..Default::default()
                },
                transparent: false,
            })
            .collect()
    }

    /// Like `objects_sharing`, but with an explicit per-object `Object::transparent` flag (spec
    /// 026) instead of always `false` -- one flag per returned object, in order.
    fn objects_sharing_with_transparency(
        mesh: mesh::MeshId,
        texture: Option<crate::renderer::texture::TextureId>,
        transparent_flags: &[bool],
    ) -> Vec<Object> {
        transparent_flags
            .iter()
            .enumerate()
            .map(|(i, &transparent)| Object {
                mesh,
                model: crate::math::translate(&crate::math::Vec3::new(i as f32, 0.0, 0.0)),
                material: Material {
                    texture,
                    ..Default::default()
                },
                transparent,
            })
            .collect()
    }

    #[test]
    fn single_object_is_one_run_of_length_one() {
        let white = set(0x10);
        let owner = crate::renderer::handle::next_owner_id();
        let meshes = [stored_mesh(0x1000, 0x1001, 3)];
        let mesh_a = mesh::MeshId::new(owner, 0);
        let objects = objects_sharing(mesh_a, None, 1);
        let instance_buffer = instances(0xD0);
        assert_eq!(
            record_objects(&objects, owner, &meshes, &[], white, instance_buffer, None),
            vec![
                RecordedCommand::InstanceBuffer(instance_buffer),
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 1,
                    first_instance: 0,
                },
            ]
        );
    }

    #[test]
    fn all_objects_sharing_mesh_and_texture_merge_into_one_run() {
        let white = set(0x10);
        let owner = crate::renderer::handle::next_owner_id();
        let meshes = [stored_mesh(0x1000, 0x1001, 3)];
        let mesh_a = mesh::MeshId::new(owner, 0);
        let objects = objects_sharing(mesh_a, None, 5);
        let instance_buffer = instances(0xD0);
        // Exactly one bind-mesh/bind-texture/draw sequence, with instance_count == objects.len(),
        // not one per object.
        assert_eq!(
            record_objects(&objects, owner, &meshes, &[], white, instance_buffer, None),
            vec![
                RecordedCommand::InstanceBuffer(instance_buffer),
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 5,
                    first_instance: 0,
                },
            ]
        );
    }

    #[test]
    fn batched_objects_keep_their_own_distinct_base_color() {
        // Two objects share mesh and texture, so they still batch into one instanced run (as
        // above), but their Material.base_color differs. Build InstanceData the same way the
        // real render path does (see mod.rs's frame-update closure) and confirm each instance
        // keeps its own tint rather than collapsing to one shared value.
        let white = set(0x10);
        let owner = crate::renderer::handle::next_owner_id();
        let meshes = [stored_mesh(0x1000, 0x1001, 3)];
        let mesh_a = mesh::MeshId::new(owner, 0);
        let objects = [
            Object {
                mesh: mesh_a,
                model: crate::math::Mat4::identity(),
                material: Material {
                    base_color: crate::math::Vec3::new(1.0, 0.0, 0.0),
                    ..Default::default()
                },
                transparent: false,
            },
            Object {
                mesh: mesh_a,
                model: crate::math::Mat4::identity(),
                material: Material {
                    base_color: crate::math::Vec3::new(0.0, 0.0, 1.0),
                    ..Default::default()
                },
                transparent: false,
            },
        ];
        let instance_buffer = instances(0xD0);
        assert_eq!(
            record_objects(&objects, owner, &meshes, &[], white, instance_buffer, None),
            vec![
                RecordedCommand::InstanceBuffer(instance_buffer),
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 2,
                    first_instance: 0,
                },
            ]
        );

        let instances: Vec<InstanceData> = objects
            .iter()
            .map(|object| {
                InstanceData::from((
                    object.model,
                    object.material.base_color,
                    object.material.specular.color,
                    object.material.specular.shininess,
                    object.material.emissive,
                ))
            })
            .collect();
        assert_ne!(instances[0].base_color, instances[1].base_color);
    }

    #[test]
    fn strictly_alternating_mesh_produces_one_run_per_object() {
        let white = set(0x10);
        let owner = crate::renderer::handle::next_owner_id();
        let meshes = [
            stored_mesh(0x1000, 0x1001, 3),
            stored_mesh(0x2000, 0x2001, 6),
        ];
        let mesh_a = mesh::MeshId::new(owner, 0);
        let mesh_b = mesh::MeshId::new(owner, 1);
        let objects: Vec<Object> = [mesh_a, mesh_b, mesh_a, mesh_b]
            .into_iter()
            .enumerate()
            .map(|(i, mesh)| Object {
                mesh,
                model: crate::math::translate(&crate::math::Vec3::new(i as f32, 0.0, 0.0)),
                material: Material::default(),
                transparent: false,
            })
            .collect();
        let instance_buffer = instances(0xD0);
        assert_eq!(
            record_objects(&objects, owner, &meshes, &[], white, instance_buffer, None),
            vec![
                RecordedCommand::InstanceBuffer(instance_buffer),
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 1,
                    first_instance: 0,
                },
                RecordedCommand::Mesh(
                    meshes[1].vertex_buffer.buffer,
                    meshes[1].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 6,
                    instance_count: 1,
                    first_instance: 1,
                },
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 1,
                    first_instance: 2,
                },
                RecordedCommand::Mesh(
                    meshes[1].vertex_buffer.buffer,
                    meshes[1].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 6,
                    instance_count: 1,
                    first_instance: 3,
                },
            ]
        );
    }

    #[test]
    fn a_a_b_b_a_produces_three_runs_in_exact_order() {
        let white = set(0x10);
        let owner = crate::renderer::handle::next_owner_id();
        let meshes = [
            stored_mesh(0x1000, 0x1001, 3),
            stored_mesh(0x2000, 0x2001, 6),
        ];
        let mesh_a = mesh::MeshId::new(owner, 0);
        let mesh_b = mesh::MeshId::new(owner, 1);
        let objects: Vec<Object> = [mesh_a, mesh_a, mesh_b, mesh_b, mesh_a]
            .into_iter()
            .enumerate()
            .map(|(i, mesh)| Object {
                mesh,
                model: crate::math::translate(&crate::math::Vec3::new(i as f32, 0.0, 0.0)),
                material: Material::default(),
                transparent: false,
            })
            .collect();
        let instance_buffer = instances(0xD0);
        assert_eq!(
            record_objects(&objects, owner, &meshes, &[], white, instance_buffer, None),
            vec![
                RecordedCommand::InstanceBuffer(instance_buffer),
                // Run 1: objects[0..2), mesh A, length 2, first_instance 0.
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 2,
                    first_instance: 0,
                },
                // Run 2: objects[2..4), mesh B, length 2, first_instance 2.
                RecordedCommand::Mesh(
                    meshes[1].vertex_buffer.buffer,
                    meshes[1].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 6,
                    instance_count: 2,
                    first_instance: 2,
                },
                // Run 3: objects[4..5), mesh A again, length 1, first_instance 4.
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 1,
                    first_instance: 4,
                },
            ]
        );
    }

    #[test]
    fn batching_key_is_resolved_descriptor_set_identity_not_option_shape() {
        let white = set(0x10);
        let owner = crate::renderer::handle::next_owner_id();
        let meshes = [stored_mesh(0x1000, 0x1001, 3)];
        let mesh_a = mesh::MeshId::new(owner, 0);
        // `sets[0]` is deliberately the SAME descriptor set as `white`; `sets[1]` is a distinct
        // one. This is contrived (a real texture store would never alias the white default), but
        // it isolates the rule under test: batching compares the RESOLVED `vk::DescriptorSet`,
        // never whether the object described its texture as `None` or `Some`.
        let sets = [white, set(0xB0)];
        let tex_same_as_white = Some(crate::renderer::texture::TextureId::new(owner, 0));
        let tex_distinct = Some(crate::renderer::texture::TextureId::new(owner, 1));

        // `None` (-> white) and `Some(id)` that resolves to that SAME set: one run of length 2.
        let objects = [
            Object {
                mesh: mesh_a,
                model: crate::math::translate(&crate::math::Vec3::new(0.0, 0.0, 0.0)),
                material: Material::default(),
                transparent: false,
            },
            Object {
                mesh: mesh_a,
                model: crate::math::translate(&crate::math::Vec3::new(1.0, 0.0, 0.0)),
                material: Material {
                    texture: tex_same_as_white,
                    ..Default::default()
                },
                transparent: false,
            },
        ];
        let instance_buffer = instances(0xD0);
        assert_eq!(
            record_objects(
                &objects,
                owner,
                &meshes,
                &sets,
                white,
                instance_buffer,
                None
            ),
            vec![
                RecordedCommand::InstanceBuffer(instance_buffer),
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 2,
                    first_instance: 0,
                },
            ]
        );

        // `None` (-> white) and `Some(id)` that resolves to a DIFFERENT set: two separate runs,
        // even though the distinct texture might render visually identical to white -- batching
        // never inspects pixel content, only bound-resource identity.
        let objects = [
            Object {
                mesh: mesh_a,
                model: crate::math::translate(&crate::math::Vec3::new(0.0, 0.0, 0.0)),
                material: Material::default(),
                transparent: false,
            },
            Object {
                mesh: mesh_a,
                model: crate::math::translate(&crate::math::Vec3::new(1.0, 0.0, 0.0)),
                material: Material {
                    texture: tex_distinct,
                    ..Default::default()
                },
                transparent: false,
            },
        ];
        assert_eq!(
            record_objects(
                &objects,
                owner,
                &meshes,
                &sets,
                white,
                instance_buffer,
                None
            ),
            vec![
                RecordedCommand::InstanceBuffer(instance_buffer),
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 1,
                    first_instance: 0,
                },
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(sets[1]),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 1,
                    first_instance: 1,
                },
            ]
        );
    }

    // --- Spec 026 (emissive materials and transparency): opaque/transparent pass split ---

    /// Runs the real two-pass sequence (`command::record`'s shape): opaque pass first, then
    /// transparent pass, each via the existing `record_objects`/`emit_object_draws` harness,
    /// concatenated in that order.
    fn record_opaque_then_transparent(
        objects: &[Object],
        owner: u64,
        meshes: &[StoredMesh],
        sets: &[vk::DescriptorSet],
        white: vk::DescriptorSet,
        instance_buffer: vk::Buffer,
        visible: Option<&[bool]>,
    ) -> Vec<RecordedCommand> {
        let (opaque_mask, transparent_mask) = opaque_and_transparent_masks(objects, visible);
        let mut commands = record_objects(
            objects,
            owner,
            meshes,
            sets,
            white,
            instance_buffer,
            Some(&opaque_mask),
        );
        commands.extend(record_objects(
            objects,
            owner,
            meshes,
            sets,
            white,
            instance_buffer,
            Some(&transparent_mask),
        ));
        commands
    }

    #[test]
    fn all_opaque_objects_match_todays_single_pass_output_with_an_empty_transparent_pass() {
        let white = set(0x10);
        let owner = crate::renderer::handle::next_owner_id();
        let meshes = [stored_mesh(0x1000, 0x1001, 3)];
        let mesh_a = mesh::MeshId::new(owner, 0);
        let objects = objects_sharing_with_transparency(mesh_a, None, &[false, false, false]);
        let instance_buffer = instances(0xD0);
        assert_eq!(
            record_opaque_then_transparent(
                &objects,
                owner,
                &meshes,
                &[],
                white,
                instance_buffer,
                None
            ),
            vec![
                // Opaque pass: byte-identical to today's single-pass output for an all-opaque
                // object list (see `all_objects_sharing_mesh_and_texture_merge_into_one_run`).
                RecordedCommand::InstanceBuffer(instance_buffer),
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 3,
                    first_instance: 0,
                },
                // Transparent pass: every object is masked out, so `emit_object_draws` only binds
                // the (shared) instance buffer and draws nothing.
                RecordedCommand::InstanceBuffer(instance_buffer),
            ]
        );
    }

    #[test]
    fn all_transparent_objects_match_todays_single_pass_output_with_an_empty_opaque_pass() {
        let white = set(0x10);
        let owner = crate::renderer::handle::next_owner_id();
        let meshes = [stored_mesh(0x1000, 0x1001, 3)];
        let mesh_a = mesh::MeshId::new(owner, 0);
        let objects = objects_sharing_with_transparency(mesh_a, None, &[true, true, true]);
        let instance_buffer = instances(0xD0);
        assert_eq!(
            record_opaque_then_transparent(
                &objects,
                owner,
                &meshes,
                &[],
                white,
                instance_buffer,
                None
            ),
            vec![
                // Opaque pass: every object is masked out.
                RecordedCommand::InstanceBuffer(instance_buffer),
                // Transparent pass: all three objects merge into one run, same shape as the
                // all-opaque case above.
                RecordedCommand::InstanceBuffer(instance_buffer),
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 3,
                    first_instance: 0,
                },
            ]
        );
    }

    #[test]
    fn interleaved_opaque_and_transparent_objects_draw_opaque_runs_then_transparent_runs_preserving_original_indices(
    ) {
        let white = set(0x10);
        let owner = crate::renderer::handle::next_owner_id();
        let meshes = [stored_mesh(0x1000, 0x1001, 3)];
        let mesh_a = mesh::MeshId::new(owner, 0);
        // opaque, transparent, opaque, transparent -- every object shares the same mesh/texture,
        // so any merging across runs would only be explained by the transparent flag, not a
        // mesh/texture change.
        let objects = objects_sharing_with_transparency(mesh_a, None, &[false, true, false, true]);
        let instance_buffer = instances(0xD0);
        assert_eq!(
            record_opaque_then_transparent(
                &objects,
                owner,
                &meshes,
                &[],
                white,
                instance_buffer,
                None
            ),
            vec![
                // Opaque pass: objects[0] and objects[2] are each their own run (objects[1]
                // between them is masked out under the opaque mask, breaking the run exactly like
                // a culled object would -- spec 022's existing mechanism). `first_instance`
                // indexes into the ORIGINAL four-object list, not a renumbered two-object subset.
                RecordedCommand::InstanceBuffer(instance_buffer),
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 1,
                    first_instance: 0,
                },
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 1,
                    first_instance: 2,
                },
                // Transparent pass: objects[1] and objects[3], same shape in reverse.
                RecordedCommand::InstanceBuffer(instance_buffer),
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 1,
                    first_instance: 1,
                },
                RecordedCommand::Mesh(
                    meshes[0].vertex_buffer.buffer,
                    meshes[0].index_buffer.buffer
                ),
                RecordedCommand::Bind(white),
                RecordedCommand::Draw {
                    index_count: 3,
                    instance_count: 1,
                    first_instance: 3,
                },
            ]
        );
    }

    #[test]
    fn out_of_date_acquire_does_not_count_as_submission() {
        assert!(!FrameOutcome::SwapchainOutOfDate { submitted: false }.submitted());
        assert!(FrameOutcome::SwapchainOutOfDate { submitted: true }.submitted());
        assert!(FrameOutcome::Rendered.submitted());
    }

    #[test]
    fn acquire_wait_orders_the_color_layout_transition() {
        assert_eq!(
            acquire_wait_stage(),
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
        );
    }

    #[test]
    fn shared_depth_dependency_covers_early_and_late_accesses() {
        assert!(depth_stages().contains(vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS));
        assert!(depth_stages().contains(vk::PipelineStageFlags::LATE_FRAGMENT_TESTS));
        assert!(!depth_stages().contains(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT));
    }

    #[test]
    fn next_frame_wraps_around() {
        assert_eq!(next_frame(0), 1);
        assert_eq!(next_frame(FRAMES_IN_FLIGHT - 1), 0);
    }
}
