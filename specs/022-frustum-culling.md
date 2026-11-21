# 022: Frustum culling

**Status**: Draft.
**Roadmap item**: Phase 3 "Frustum culling: basic visibility culling before draw submission".
**Dependencies**: Spec 006's `Camera` (`view`/`proj`); spec 007's `Object`/per-object model matrix;
spec 015's `MeshId`/renderer-owned mesh store (`mesh.rs`); spec 016's contiguous-run instance
batching (`command.rs`) — culling must not break its "contiguous-only, no reordering" rule; spec 008's
diagnostic overlay (`diagnostics.rs`) — this spec extends its scene-count line.

## Goal

Skip objects whose bounding volume lies entirely outside the camera's view frustum before they reach
instance batching and draw submission, so scenes with many objects spread across a large area don't
pay GPU cost for geometry the camera can't see. Each mesh gets a local-space bounding volume computed
once at creation time; each frame, every object's volume is transformed into world space by its model
matrix and tested against the camera's frustum planes. Two bounding-volume representations are
supported per mesh — a bounding sphere (cheap, rotation-invariant) and an axis-aligned bounding box
(tighter fit, more CPU work) — chosen by the caller per mesh so cost vs. culling tightness is a
caller decision, not a fixed engine default.

## Non-goals

- Hierarchical/spatial acceleration (BVH, octree, spatial hash) — this spec is brute-force per-object
  testing only. At `MAX_INSTANCES_PER_FRAME` (4096), O(n) plane tests are cheap; revisit only if
  profiling shows otherwise.
- Occlusion culling, portal/cell culling, or any visibility test besides "is the bounding volume
  outside the camera frustum."
- Culling the shadow pass. The light's frustum differs from the camera's — an object outside the
  camera's view can still cast a visible shadow — so `record_shadow_pass` keeps rendering the full,
  unfiltered object list exactly as today. Shadow-aware culling (against the light's frustum) is a
  later spec if it's ever needed.
- Per-triangle, per-submesh, or GPU/compute-shader culling — Phase 4 territory (compute shaders are
  explicitly future work on `ROADMAP.md`).
- A runtime toggle to disable culling. Visibility is exposed read-only via the diagnostic overlay's
  object counts (see below); there is no public flag to turn culling off.
- Changing `create_mesh`'s existing signature or behavior. It keeps defaulting to a bounding sphere;
  `BoundingVolume::Aabb` is opt-in via a new `create_mesh_with_options`, mirroring spec 014's
  `create_texture_with_options` precedent.

## Public API

```rust
/// Per-mesh choice of local-space bounding volume used for frustum culling. `Sphere` is cheaper
/// (rotation-invariant, no recomputation under non-uniform scale beyond a radius scale) and is
/// `create_mesh`'s default; `Aabb` is a tighter fit at more per-frame CPU cost.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum BoundingVolume {
    #[default]
    Sphere,
    Aabb,
}

impl VulkanRenderer {
    // Unchanged signature and behavior; now implicitly uses `BoundingVolume::Sphere`.
    pub fn create_mesh(&mut self, vertices: &[Vertex], indices: &[Index]) -> Result<MeshId>;

    /// Same validation/upload as `create_mesh`, plus computing the chosen local-space bounding
    /// volume from `vertices` for later per-frame culling.
    pub fn create_mesh_with_options(
        &mut self,
        vertices: &[Vertex],
        indices: &[Index],
        bounding_volume: BoundingVolume,
    ) -> Result<MeshId>;
}
```

`src/renderer/diagnostics.rs`'s `RendererStats` gains two fields, populated from the most recently
submitted scene frame (overlay geometry excluded, matching every existing field's convention):

```rust
pub struct RendererStats<'a> {
    // ...existing fields unchanged...
    pub visible_objects: usize,
    pub culled_objects: usize,
}
```

`Diagnostics::format`'s existing `Scene: {draws} draws | {instances} instances | {indices} indices`
line gains a trailing segment, e.g. `| 31/42 objects (11 culled)`.

## Vulkan objects

None. This is a pure CPU pre-filter: no new `Vk*` object, descriptor, or pipeline state, and no change
to the instance buffer's size or write pattern (see Interactions below for why that constraint shaped
the actual integration more than a first read of "filter the object list" suggests).

## Interactions

- **`mesh.rs`**: `StoredMesh` gains a computed local-space bounding volume (sphere: center + radius;
  AABB: min/max corners) derived once from `vertices` in `create_mesh`/`create_mesh_with_options`, per
  the mesh's `BoundingVolume` choice. No change to `validate_mesh_input`.
- **New `src/renderer/culling.rs`** (pure math, no Vulkan calls — unit-testable without a GPU, same
  rationale as `device.rs`/`swapchain.rs`/`error.rs`'s existing pure-logic tests): a `Frustum` type
  built from the camera's combined `proj * view` matrix via standard plane extraction, plus
  world-space sphere-vs-frustum and AABB-vs-frustum intersection tests. Local-space bounds are
  transformed into world space by each object's `model` matrix before testing: a sphere's center is
  transformed and its radius scaled by the model matrix's largest per-axis scale factor (a
  conservative bound under non-uniform scale — never a false cull); an AABB's 8 local corners are
  transformed and a new world-space AABB is recomputed from their extents (the standard conservative
  approach for a rotated box, looser than a true oriented box but never a false cull).
- **`mod.rs`'s `render_objects_with_text`**: handle validation (`resolve_mesh`, `resolve_texture_set`,
  `validate_material`) still runs over the **full**, unfiltered object list first, unchanged — an
  invalid handle on an off-screen object must still reject the whole frame, exactly as spec 015
  established, regardless of visibility. **Not** a filtered/compacted object list (an earlier draft of
  this spec assumed that; implementation found it unworkable — see below): `culling::visible_mask`
  computes a same-length `Vec<bool>` instead, and `objects` itself is passed to
  `frame_context.draw_frame` unchanged. The reason is `command.rs`'s `record`: it writes ONE
  `InstanceData` per object into the per-frame instance buffer, in `objects`' original order, and BOTH
  `record_shadow_pass` and the main pass's `emit_object_draws` index into that same buffer by position.
  A compacted main-pass-only list would desync from the buffer's actual layout unless the buffer held
  two different layouts at once (doubling its capacity — exactly the "new Vulkan object/pipeline state"
  this spec's Non-Goals rule out). Keeping `objects` unchanged and threading the mask through instead
  avoids that entirely. `emit_object_draws` gained an `Option<&[bool]>` parameter: `None` reproduces
  every pre-existing caller's behavior exactly (shadow pass, and every test from before this spec); a
  culled object (mask `false`) breaks a same-mesh/same-texture batching run exactly like a mesh/texture
  change would, since one instanced draw call cannot skip a single instance in the middle — so a culled
  object *between* two otherwise-batchable survivors costs one extra draw call (a missed optimization,
  never a correctness bug), while consecutive survivors with no culled object between them still batch
  into one draw, same as without culling. The filtered-list/compaction framing in this spec's original
  Public API and Test plan sections is superseded by this mask-based design; see Outcome.
- **`diagnostics.rs`**: `visible_objects`/`culled_objects` are populated from the same filtering pass
  (visible = filtered list length, culled = original length minus that), threaded through `stats()`
  the same way `scene_draw_calls` etc. already are.
- **`command.rs`'s `record_shadow_pass`**: unchanged — receives the original, unfiltered object list
  (see Non-goals).

## Test plan

- Unit tests (no GPU) in `culling.rs`: `Frustum::from_view_proj` extracts 6 planes with correct
  normals/distances for a known perspective matrix (checked against hand-computed expected planes);
  sphere fully inside → visible, fully beyond each of the 6 planes individually → culled, straddling
  a plane → visible (conservative: no false negatives); same three cases for AABB; a non-uniformly
  scaled/rotated object's sphere and AABB are each still conservative (a known off-axis case that
  would falsely cull under a naive radius/extent transform must pass).
- Unit tests in `mesh.rs`: `create_mesh`'s computed bounding volume defaults to `Sphere` and matches a
  hand-computed center/radius for a small fixture mesh; `create_mesh_with_options` with `Aabb` matches
  a hand-computed min/max.
- Unit tests in `mod.rs`/`command.rs` (extending the existing batching test pattern, e.g. the
  `batched_objects_keep_their_own_distinct_base_color`/`batching_key_is_resolved_descriptor_set_identity_not_option_shape`
  style): an object list with some objects placed outside a fixed test frustum yields a filtered list
  that excludes exactly those objects, preserves the order/contiguity of the rest, and an invalid
  mesh/texture handle on an off-screen object still rejects the frame before any filtering happens.
- Unit test in `diagnostics.rs`: extend `formats_explicit_camera_metrics_and_unavailable_timing` (or
  add a sibling test) asserting the new `visible_objects`/`culled_objects` fields appear correctly in
  the formatted string.
- Headless GPU acceptance (per spec 019's infra): **not** a new golden PNG — a culled object and an
  object the GPU rasterizer clips for being outside the frustum produce identical pixels either way,
  so a pixel comparison cannot distinguish "culled before submission" from "submitted and clipped
  normally." The provable signal is `stats()`'s counts instead: render a scene with one object inside
  the test camera's frustum and one placed far outside it, and assert (a) `stats().culled_objects ==
  1` and `visible_objects == 1`, (b) the pixel output is byte-identical to rendering the in-frustum
  object alone (proving the culled object contributes nothing, consistent with it also being outside
  the GPU's clip volume), and (c) `scene_instances`/`scene_draw_calls` reflect only the visible object.
  Confirm all pre-existing goldens remain byte-identical (none of their existing scenes have any object
  outside frustum, so filtering is a no-op for them).
- Manual verification: `cargo run --example cube` (or `model`), move the free-fly camera so part of
  the scene leaves view, and confirm via the F3 overlay's new culled count that it rises as expected
  and the visible geometry on screen matches — no popping or incorrect disappearance of objects still
  partially in view. [human]

## Open questions

- Exact plane-extraction convention (row-major vs. column-major, and which `m2s2-math` `Mat4`
  indexing matches) — resolve during implementation against a hand-verified test matrix.
- Whether `Object` needs to become `Copy`/`Clone` (it currently is neither) to build a filtered
  `Vec<Object>`, or whether filtering should instead produce an index/bool mask consumed by
  `draw_frame`/`emit_object_draws` without copying — resolve during implementation; either is an
  internal detail, not part of this spec's public contract.
- Whether to additionally cull before or after the spec 016 batching groups objects by
  mesh+resolved-texture-descriptor-set key, vs. filtering the flat object list first and letting
  existing batching run over the shorter list unchanged (this spec assumes the latter, as it requires
  no change to `command.rs`'s batching logic itself) — confirm this holds up once implementation
  starts.

## Outcome

(Filled in after implementation.)
