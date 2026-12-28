# Engine Roadmap

Feature roadmap for `m2s2-rust-vulkan`, organized the way most real-time rendering engines factor their
feature set: a render loop, standard rendering features, scene/asset infrastructure, then advanced rendering.
Each phase lists what a typical engine has at that stage and what it maps to in this repo.

This file answers "what are we building and in what order." For "how do I learn what I need to build it," see
[LEARNING_PATH.md](LEARNING_PATH.md). For "how a feature gets specified before it's coded," see
[SPEC_PROCESS.md](SPEC_PROCESS.md).

Status of each phase's items is tracked as checkboxes here; broader done/not-done narrative for what already
exists lives in [CLAUDE.md](CLAUDE.md#status) — this file doesn't duplicate that, only extends it forward.

## Phase 0: Foundations — done

Instance/device/swapchain, validation layers, error handling, the `m2s2-math` layer, CI quality gates, and
release automation. See [CLAUDE.md](CLAUDE.md#status) for the detailed list. Nothing left to do here to move
on to Phase 1.

## Phase 1: Core render loop

The minimum an engine needs to put anything on screen at all. This is implemented across `pipeline.rs`, `buffer.rs`, and
`command.rs`.

- [x] **Shader pipeline**: GLSL compiled offline to SPIR-V via `glslc`, committed to `shaders/*.spv`, loaded
      via `include_bytes!` + `ash::util::read_spv` — see
      [specs/001-graphics-pipeline.md](specs/001-graphics-pipeline.md) for why build-time `shaderc`
      compilation was passed over for now
- [x] **Graphics pipeline object**: vertex input, input assembly, viewport/scissor, rasterization state,
      color blend state
- [x] **Render target strategy**: dynamic rendering (`VK_KHR_dynamic_rendering`, core in Vulkan 1.3) vs.
      classic render pass + framebuffer objects — **decide this before writing `pipeline.rs`**, not after.
      Dynamic rendering avoids framebuffer-object bookkeeping and composes far better with the multi-pass
      work in Phase 4 (shadow maps, deferred shading, post-processing all become "render into a different
      set of attachments," not "build another framebuffer graph"). Retrofitting this later means rewriting
      `pipeline.rs` and every draw call.
- [x] **Command pool & buffers**: recorded per-frame; structure recording so it can later be split per
      render pass (Phase 4 multi-threading) instead of one monolithic record function
- [x] **Synchronization**: semaphores (image-available, render-finished), fences (frame-in-flight), a named
      `FRAMES_IN_FLIGHT` constant rather than a hardcoded `2` scattered through the code
- [x] **Memory allocation strategy**: adopt `gpu-allocator` now rather than raw `vkAllocateMemory` per
      buffer/image — this is a foundational decision `buffer.rs` and later texture support both build on;
      switching allocators after buffer/image code exists is a rewrite, not an addition
- [x] **Vertex & index buffers**: staging buffer → device-local transfer pattern
- [x] **Swapchain recreation** on resize
- [x] **First triangle** rendered end-to-end

**Milestone**: hardcoded triangle renders and survives a window resize.

## Phase 2: Standard rendering features

What separates "a triangle renders" from "a usable rendering engine" for simple 3D scenes.

- [x] **Depth buffer** and depth testing — see [specs/006-uniforms-depth-camera.md](specs/006-uniforms-depth-camera.md)
- [x] **Uniform buffers & descriptor sets**: per-frame camera matrices (model transforms use push constants) via `m2s2-math` — see [specs/006](specs/006-uniforms-depth-camera.md)
- [x] **Push constants** for small, frequently-updated per-draw data — [spec 007](specs/007-multiple-objects-and-push-constants.md)
- [x] **Camera**: view/projection using `src/math.rs`'s existing `perspective`/`look_at` — see [specs/006](specs/006-uniforms-depth-camera.md)
- [x] **Textures**: image loading, `VkImage`/`VkImageView` creation, layout transitions, samplers — [spec 010](specs/010-textures.md).
- [x] **Mipmaps**: opt-in full mip chains for RGBA8 sRGB textures (`create_texture_with_options`,
      `Mipmaps::Generate`), GPU-blit-generated at upload time; `create_texture` (the default) is
      unchanged single-level behavior — [spec 014](specs/014-texture-mipmaps.md).
- [x] **Multiple draw calls**: independently transformed copies of one mesh through one pipeline — [spec 007](specs/007-multiple-objects-and-push-constants.md)
- [x] **Basic instancing**: consecutive objects sharing a resolved mesh+texture now render via one
      instanced indexed draw instead of one draw per object — [spec 016](specs/016-gpu-instancing.md).
      Contiguous-only batching, no reordering; `MAX_INSTANCES_PER_FRAME = 4096`.
- [x] **Text drawing and diagnostic overlay**: reusable text submissions; camera position, FPS/CPU frame interval, scene counts, device and swapchain state — [spec 008](specs/008-diagnostic-text-overlay.md). Shared sampled-R8 uploads are available; general textures remain below.
- [x] **Basic lighting**: Phong/Blinn-Phong (ambient + diffuse + specular), normals, one or more point/
      directional lights. [Spec 011](specs/011-directional-lighting.md) implemented per-vertex normals
      and a single directional ("sun") light with per-pixel diffuse + ambient shading (plus the cube
      example's free-fly camera); [spec 013](specs/013-specular-lighting.md) added the Blinn-Phong
      specular highlight (per-object color/shininess, camera-dependent); [spec 018](specs/018-point-lighting.md)
      added up to eight positioned, colored, finite-range point lights sharing the same diffuse/specular
      response. Spot lights remain a future spec (018's Non-goals).

**Milestone**: a lit, textured 3D scene with a movable camera and more than one object.

**Safety cleanup (done):** [spec 012](specs/012-resource-ownership-and-memory-safety.md)
landed the resource-ownership/memory-safety work ahead of further rendering features — private owners +
safe `with_window`/`unsafe new` constructors, bounded exclusive mapped writes, ownership-consuming
destruction, and a terminal-failure leak policy. Two scoped items deferred (ManuallyDrop→Option for the
six core owners; upload staging leak-on-terminal) — see the spec Outcome.

Completed follow-ups: [013](specs/013-specular-lighting.md) specular lighting,
[018](specs/018-point-lighting.md) point lighting, [019](specs/019-headless-rendering-and-golden-image-tests.md)
headless/golden tests, [015](specs/015-multiple-mesh-resources.md) multiple mesh resources,
[016](specs/016-gpu-instancing.md) GPU instancing, and [014](specs/014-texture-mipmaps.md) texture
mipmaps.

Completed next: [017](specs/017-directional-shadow-mapping.md) directional shadows. Numbering
identifies documents, not a mandatory execution sequence.

## Phase 3: Scene & asset infrastructure

Since this library is explicitly scoped to Vulkan mechanics (see [CLAUDE.md](CLAUDE.md)'s Architecture
section — no window/event-loop ownership), scene graph and asset ownership need a clear boundary: what the
library owns vs. what it hands back to the caller (the tutorial project and the C++ port each want scene
management their own way).

- [x] **Mesh/texture resource handles**: renderer-owned resources with typed handles and foreign-handle
      rejection — [spec 015](specs/015-multiple-mesh-resources.md). Public buffer/image/pipeline handles
      remain outside the high-level API; unloading and slot reuse are deferred.
- [x] **Model loading**: glTF geometry/transform/texture-reference loading (no scene graph, no
      material system, no animation) — [spec 020](specs/020-model-loading.md). Proven against a
      20-part externally authored mesh. OBJ remains a future option per "and/or".
- [x] **Material system**: `Material { texture, base_color, specular }` on `Object`; glTF's
      `baseColorFactor` now surfaces through `LoadedMesh` — [spec 021](specs/021-material-system.md).
      Metallic/roughness/emissive/normal maps/alpha remain a future PBR-materials spec.
- [x] **Scene graph**: decided and documented — hierarchical transforms are the *caller's*
      responsibility, not this library's; the existing flat `Object`/`render_objects_with_text` API
      needed no change. Proven by `examples/tank.rs`'s chassis→turret→barrel hierarchy — [spec
      023](specs/023-scene-graph-ownership.md)
- [x] **Frustum culling**: basic visibility culling before draw submission — per-mesh
      `BoundingVolume` (sphere/AABB) choice, camera-frustum test applied before the main pass's
      draw submission; the shadow pass always renders the full scene — [spec 022](specs/022-frustum-culling.md).
- [x] **Generic keyframe animation**: format-agnostic per-part rigid-transform sampling/playback
      (`AnimationClip`/`Keyframe`, `sample_pose`, `advance_playback_time`, `animate_object`,
      `animated_model_matrix`), lifted from a downstream consumer's own working sampler — no
      skinning, no scene-graph involvement — [spec 024](specs/024-generic-keyframe-animation.md).
- [x] **Emissive materials & transparency**: self-lit `emissive` tint on `Material` (additive, no
      HDR/tonemapping) and a per-object `transparent` draw pass (dynamic rendering, blend enabled,
      depth-tested but not depth-writing) for a small number of simultaneous glowing/translucent
      objects; no back-to-front sorting or general transparency system — [spec
      026](specs/026-emissive-materials-and-transparency.md).

**Milestone**: load and render an external glTF model with materials, through the resource-handle API rather
than raw Vulkan handles.

## Phase 4: Advanced rendering

This is the phase the Phase 1 decisions (dynamic rendering, per-pass-splittable command recording,
`gpu-allocator`) are specifically there to make cheap instead of expensive.

- [ ] **Render graph / multi-pass architecture**: ordered passes with attachment dependencies, built on
      dynamic rendering from Phase 1
- [x] **Shadow mapping**: depth-only pass + hard directional-shadow sampling — [spec 017](specs/017-directional-shadow-mapping.md).
- [ ] **Deferred shading**: G-buffer pass + lighting pass
- [ ] **Post-processing**: tone mapping, bloom, screen-space effects as additional passes in the render graph
- [ ] **PBR materials**: metallic/roughness workflow, image-based lighting
- [ ] **MSAA** / other anti-aliasing
- [ ] **Compute shaders**: GPGPU pass type, particle systems
- [ ] **Multi-threaded command recording**: split across the per-pass command buffers from Phase 1

**Milestone**: a deferred-shaded, shadowed, PBR-lit scene with post-processing.

## Phase 5: Engine-level concerns

Cross-cutting concerns that matter because this is a *reusable library*, not a single application.

- [x] **Headless rendering and golden-image test infrastructure**: `#[cfg(test)]`-only offscreen
      rendering (no window/surface) plus PNG-backed golden-image comparison with tolerance, so any
      future rendering feature can be tested for actual pixel correctness, not just "it compiles and
      doesn't crash." Pulled forward as a prerequisite for spec 018 (point lighting)'s GPU acceptance
      tests — see spec 019.
- [ ] **Debug tooling integration**: `VK_EXT_debug_utils` object naming and command buffer labels, so
      RenderDoc/validation output is legible per-consumer
- [ ] **Bindless / descriptor indexing**: reduces per-draw descriptor churn, relevant once Phase 3's asset
      count grows
- [ ] **Robust resize/minimize handling**: zero-size swapchains, device-lost recovery
- [ ] **Performance profiling hooks**: timestamp queries, GPU frame timing exposed to the caller
- [ ] **Ray tracing** (stretch): `VK_KHR_ray_tracing_pipeline` / ray query, only if a consumer needs it

Items here can be pulled forward if a specific milestone in the tutorial project or the C++ port needs them
sooner — this phase is a backlog, not a strict sequence.
