# Frustum culling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Skip objects whose bounding volume lies entirely outside the camera's view frustum before they reach instance batching and draw submission, with a per-mesh choice (sphere, cheap; AABB, tighter) of bounding volume, and surface visible/culled counts via the existing F3 diagnostic overlay.

**Architecture:** A new pure-math module (`src/renderer/culling.rs`, no Vulkan calls) builds a 6-plane `Frustum` from the camera's combined `proj * view` and tests world-space spheres/AABBs against it — unit-testable without a GPU, same rationale as `device.rs`/`swapchain.rs`. `mesh.rs` gains the caller-facing `BoundingVolume` choice and the per-mesh `LocalBounds` computed once at upload time. `culling.rs` composes the two (`is_visible`) and exposes one glue function, `filter_visible`, called identically from both independent render paths this codebase already has — `mod.rs`'s `VulkanRenderer::render_objects_with_text` and `headless.rs`'s `HeadlessRenderer::render_frame_with_text` — right after their existing handle-validation loop and before batching/draw submission, so an invalid handle on an off-screen object still rejects the whole frame first. `Object` gains `Copy`/`Clone` (every field already is) so filtering can build an owned, order-preserving `Vec<Object>` without touching `command.rs`'s batching logic at all.

**Tech Stack:** Rust, `ash`/Vulkan (existing pipeline/instance-buffer machinery), `m2s2-math` (`Mat4`/`Vec3`, row-major storage, `M * v` with `v` as a column vector — confirmed via `m2s2-math-0.2.2/src/matrix/mod.rs`'s `get(row, col) -> data[row * COLS + col]` and `mat_mul_vec.rs`'s `sum += data[i*cols+j] * rhs[j]`).

**Spec:** [specs/022-frustum-culling.md](../../../specs/022-frustum-culling.md)

## Global Constraints

- Shadow pass (`command::record_shadow_pass`) is untouched: both renderers must keep feeding it the **original, unfiltered** object list. Only the main scene pass's object list is filtered.
- Handle validation (`resolve_mesh`, `resolve_texture_set`, `validate_material`) still runs over the full, unfiltered object list first, in both renderers — an invalid handle on an off-screen object must still reject the whole frame regardless of visibility.
- Filtering must preserve input order (spec 016's batching is "contiguous-only, no reordering" — culling may only shorten a run, never reorder the list).
- `create_mesh`'s existing signature/behavior is unchanged (implicitly `BoundingVolume::Sphere`); `BoundingVolume::Aabb` is opt-in only via a new `create_mesh_with_options`, on **both** `VulkanRenderer` (`mod.rs`) and `HeadlessRenderer` (`headless.rs`) — mirrors the existing `create_texture`/`create_texture_with_options` pair already duplicated across both.
- Both conservative-transform helpers (sphere radius under non-uniform scale, AABB corners under rotation) must never shrink the true extent — a false cull (visible object dropped) is a correctness bug; a false negative-cull (culling an object that should've been culled) is only a missed optimization, never acceptable to trade away for the former.
- No new `Vk*` object, descriptor, or pipeline state — this is a pure CPU pre-filter.
- No pixel-comparison golden can prove culling ran (GPU clipping produces identical pixels regardless) — acceptance must assert on `visible_objects`/`culled_objects`/`scene_instances` counts, not just pixels.

## Review Focus

- A non-uniformly scaled or rotated object (e.g. a wall mesh scaled 1x1x5 and rotated 45° about Y) must never be falsely culled — the most likely way a naive radius/extent transform breaks conservatism.
- An object list with a culled object in the *middle* of an otherwise-contiguous same-mesh-same-texture run must still batch the remaining visible objects into one instanced draw, not fragment into extra draw calls — a filter that doesn't preserve exact input order would silently break spec 016's batching invariant.
- An invalid `MeshId`/`TextureId` on an object that is *also* outside the frustum must still reject the entire frame — a filter applied before validation (instead of after) would silently mask a caller bug on off-screen geometry.
- An empty `objects` slice (already a documented case — "clears and presents the frame without drawing geometry") must still produce `visible_objects == 0`, `culled_objects == 0`, not a panic or division-by-zero in the diagnostic percentage/format path.
- A mesh created via the existing `create_mesh` (no explicit `BoundingVolume`) must report the exact same visibility result after this change as it would with no culling at all, for every pre-existing example/golden scene — none of their objects may ever be dropped, or every existing golden regresses.

---

## Task 1: `culling.rs` — frustum extraction and intersection tests

**Files:**
- Create: `src/renderer/culling.rs`
- Modify: `src/renderer/mod.rs` (add `pub(crate) mod culling;`, alphabetically between `mod cleanup;` and `pub mod command;`... actually between `command` and `depth` — insert as `mod culling;` right after `pub mod command;`)
- Test: inline `#[cfg(test)] mod tests` in `src/renderer/culling.rs`

**Interfaces:**
- Produces (used by Task 3): `pub(crate) struct Frustum { .. }`, `impl Frustum { pub(crate) fn from_view_proj(view_proj: Mat4) -> Self; pub(crate) fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool; pub(crate) fn intersects_aabb(&self, min: Vec3, max: Vec3) -> bool; }`

- [ ] **Step 1: Write the failing tests**

```rust
use crate::math::{to_radians, look_at, perspective, Mat4, Vec3};

fn test_frustum() -> Frustum {
    // Eye at (0,0,5) looking at the origin, 90-degree vertical FOV, near 0.1, far 100.
    let view = look_at(&Vec3::new(0.0, 0.0, 5.0), &Vec3::new(0.0, 0.0, 0.0), &Vec3::new(0.0, 1.0, 0.0));
    let proj = perspective(to_radians(90.0), 1.0, 0.1, 100.0);
    Frustum::from_view_proj(proj * view)
}

#[test]
fn sphere_at_target_is_visible() {
    assert!(test_frustum().intersects_sphere(Vec3::new(0.0, 0.0, 0.0), 0.1));
}

#[test]
fn sphere_far_to_the_side_is_culled() {
    assert!(!test_frustum().intersects_sphere(Vec3::new(1000.0, 0.0, 0.0), 1.0));
}

#[test]
fn sphere_far_above_is_culled() {
    assert!(!test_frustum().intersects_sphere(Vec3::new(0.0, 1000.0, 0.0), 1.0));
}

#[test]
fn sphere_behind_the_camera_is_culled() {
    assert!(!test_frustum().intersects_sphere(Vec3::new(0.0, 0.0, 10.0), 1.0));
}

#[test]
fn sphere_beyond_far_plane_is_culled() {
    assert!(!test_frustum().intersects_sphere(Vec3::new(0.0, 0.0, -200.0), 1.0));
}

#[test]
fn sphere_straddling_a_side_plane_is_visible() {
    // Large radius pokes back into the frustum even though the center is outside it --
    // conservative intersection must never produce a false cull.
    assert!(test_frustum().intersects_sphere(Vec3::new(6.0, 0.0, 0.0), 10.0));
}

#[test]
fn aabb_at_target_is_visible() {
    assert!(test_frustum().intersects_aabb(Vec3::new(-0.1, -0.1, -0.1), Vec3::new(0.1, 0.1, 0.1)));
}

#[test]
fn aabb_far_to_the_side_is_culled() {
    assert!(!test_frustum().intersects_aabb(Vec3::new(990.0, -1.0, -1.0), Vec3::new(1010.0, 1.0, 1.0)));
}

#[test]
fn aabb_beyond_far_plane_is_culled() {
    assert!(!test_frustum().intersects_aabb(Vec3::new(-1.0, -1.0, -210.0), Vec3::new(1.0, 1.0, -190.0)));
}

#[test]
fn aabb_straddling_a_side_plane_is_visible() {
    assert!(test_frustum().intersects_aabb(Vec3::new(-20.0, -1.0, -1.0), Vec3::new(20.0, 1.0, 1.0)));
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib culling:: -- --nocapture`
Expected: FAIL (compile error — `Frustum` not yet defined).

- [ ] **Step 3: Implement `Frustum` in `src/renderer/culling.rs`**

A `Plane { normal: Vec3, d: f32 }` with `signed_distance(&self, p: Vec3) -> f32 { self.normal.dot(&p) + self.d }` (treat `normal`/`d` as un-normalized plane coefficients — normalizing isn't required for a sign/conservative test, only for distance *magnitude*, which nothing here needs). `from_view_proj` extracts 6 planes from `view_proj`'s rows (`get(row, col)`), using the Vulkan `[0,1]` depth-range adaptation of the standard Gribb–Hartmann method: left = row0+row3, right = row3-row0, bottom = row1+row3, top = row3-row1, near = row2 (not row2+row3 — Vulkan's near plane is `z >= 0`, not `z >= -w`), far = row3-row2. Each row's (A,B,C,D) becomes one `Plane { normal: Vec3::new(A,B,C), d: D }`. `intersects_sphere` returns `true` iff every plane's `signed_distance(center) >= -radius`. `intersects_aabb` returns `true` iff, for every plane, the AABB corner most aligned with the plane's normal (component-wise: `x = if normal.x() >= 0 { max.x() } else { min.x() }`, same for y/z — the standard "positive vertex" trick, avoiding a full 8-corner test) has `signed_distance >= 0`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib culling::`
Expected: PASS, 10/10.

- [ ] **Step 5: Commit**

```bash
git add src/renderer/culling.rs src/renderer/mod.rs
git commit -m "feat(renderer): add frustum plane extraction and sphere/AABB intersection tests"
```

---

## Task 2: `BoundingVolume`/`LocalBounds` and `create_mesh_with_options`

**Files:**
- Modify: `src/renderer/mesh.rs` (`BoundingVolume`, `LocalBounds`, `compute_local_bounds`, `StoredMesh.bounds`, `upload_mesh` gains a `volume` parameter)
- Modify: `src/renderer/mod.rs` (`VulkanRenderer::create_mesh` delegates to a new `create_mesh_with_options`)
- Modify: `src/renderer/headless.rs` (`HeadlessRenderer::create_mesh` delegates likewise; mirrors the existing `create_texture`/`create_texture_with_options` split there)
- Modify: `src/lib.rs` (re-export `BoundingVolume` alongside `MeshId`)
- Test: inline `#[cfg(test)] mod tests` in `src/renderer/mesh.rs`

**Interfaces:**
- Consumes: nothing from Task 1.
- Produces (used by Task 3): `pub enum BoundingVolume { Sphere, Aabb }` (`#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]`, `#[default]` on `Sphere`); `pub(crate) enum LocalBounds { Sphere { center: Vec3, radius: f32 }, Aabb { min: Vec3, max: Vec3 } }`; `StoredMesh.bounds: LocalBounds` (`pub(super)`, same visibility as its other fields); `pub(crate) fn compute_local_bounds(vertices: &[Vertex], volume: BoundingVolume) -> LocalBounds`.
- Produces (used by Task 4's wiring, no behavior change yet): `VulkanRenderer::create_mesh_with_options(&mut self, vertices: &[Vertex], indices: &[Index], volume: BoundingVolume) -> Result<MeshId>`; same signature on `HeadlessRenderer`.

- [ ] **Step 1: Write the failing tests**

```rust
fn cube_vertices() -> [Vertex; 8] {
    // A unit cube centered at the origin, side length 1 (corners at +/-0.5 on every axis).
    // color/uv/normal are irrelevant to bounds and left at a fixed placeholder value.
    let mut out = [vertex(); 8]; // `vertex()` already exists in this test module
    let corners = [-0.5f32, 0.5f32];
    let mut i = 0;
    for &x in &corners {
        for &y in &corners {
            for &z in &corners {
                out[i].position = Vec3::new(x, y, z);
                i += 1;
            }
        }
    }
    out
}

#[test]
fn compute_local_bounds_sphere_covers_a_unit_cube() {
    let vertices = cube_vertices();
    let LocalBounds::Sphere { center, radius } = compute_local_bounds(&vertices, BoundingVolume::Sphere) else {
        panic!("expected a sphere");
    };
    assert_eq!(center, Vec3::new(0.0, 0.0, 0.0));
    // Half-diagonal of a unit cube: sqrt(0.5^2 * 3) ~= 0.8660.
    assert!((radius - 0.8660254).abs() < 1e-4);
}

#[test]
fn compute_local_bounds_aabb_matches_a_unit_cube() {
    let vertices = cube_vertices();
    let LocalBounds::Aabb { min, max } = compute_local_bounds(&vertices, BoundingVolume::Aabb) else {
        panic!("expected an aabb");
    };
    assert_eq!(min, Vec3::new(-0.5, -0.5, -0.5));
    assert_eq!(max, Vec3::new(0.5, 0.5, 0.5));
}

#[test]
fn bounding_volume_default_is_sphere() {
    assert_eq!(BoundingVolume::default(), BoundingVolume::Sphere);
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib mesh:: -- --nocapture`
Expected: FAIL (compile error — `BoundingVolume`/`LocalBounds`/`compute_local_bounds` not yet defined).

- [ ] **Step 3: Implement in `src/renderer/mesh.rs`, then wire `create_mesh_with_options`**

`compute_local_bounds` for `BoundingVolume::Sphere`: `center` is the arithmetic mean of `vertices`' positions; `radius` is the max distance from `center` to any vertex position (use `Vector3Ops::length` on the difference). For `BoundingVolume::Aabb`: `min`/`max` are the per-component min/max across all vertex positions (fold with `f32::min`/`f32::max` per component — `Vec3` has no built-in component-wise min/max). `upload_mesh` gains a `volume: BoundingVolume` parameter, calls `compute_local_bounds(vertices, volume)` after `validate_mesh_input` succeeds, and stores the result in `StoredMesh.bounds`. In `mod.rs`: add `create_mesh_with_options` mirroring `create_texture_with_options`'s shape exactly (`ensure_not_terminal`, call `mesh::upload_mesh(..., options)`, `self.guard(..)`, push, return `MeshId::new(...)`); `create_mesh` becomes `self.create_mesh_with_options(vertices, indices, BoundingVolume::default())`. Same split in `headless.rs`'s `create_mesh`/new `create_mesh_with_options`, mirroring its existing `create_texture`/`create_texture_with_options` pair exactly (including the `terminal` check and `#[allow(dead_code)]` convention it already uses for the `_with_options` variant if the non-options path remains the only one exercised by today's tests).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo build --all-targets && cargo test --lib mesh::`
Expected: `cargo build` succeeds (confirms every `upload_mesh` call site — `mod.rs`, `headless.rs` — was updated to pass a `BoundingVolume`); tests PASS, 3/3 new plus all pre-existing `mesh::` tests still passing.

- [ ] **Step 5: Commit**

```bash
git add src/renderer/mesh.rs src/renderer/mod.rs src/renderer/headless.rs src/lib.rs
git commit -m "feat(renderer): add per-mesh BoundingVolume choice and create_mesh_with_options"
```

---

## Task 3: Conservative world-space transforms and `is_visible`

**Files:**
- Modify: `src/renderer/culling.rs` (`transform_sphere`, `transform_aabb`, `is_visible`)
- Test: inline `#[cfg(test)] mod tests` in `src/renderer/culling.rs`

**Interfaces:**
- Consumes: Task 1's `Frustum`; Task 2's `LocalBounds`.
- Produces (used by Task 4): `pub(crate) fn is_visible(bounds: &LocalBounds, model: Mat4, frustum: &Frustum) -> bool`.

- [ ] **Step 1: Write the failing tests**

```rust
use crate::math::rotate;
use crate::renderer::mesh::LocalBounds;

#[test]
fn transform_sphere_scales_radius_by_largest_axis_conservatively() {
    // Non-uniform scale (1, 1, 3) composed with a 45-degree rotation about Y: the true max
    // extent along any axis is 3x the local radius, never less.
    // `Mat4::scale` is `m2s2_math::Transform4x4::scale` (already re-exported via `crate::math::Transform4x4`).
    let model = rotate(&Vec3::new(0.0, 1.0, 0.0), to_radians(45.0)) * Mat4::scale(Vec3::new(1.0, 1.0, 3.0));
    let (_, radius) = transform_sphere(Vec3::new(0.0, 0.0, 0.0), 1.0, model);
    assert!(radius >= 3.0 - 1e-4);
}

#[test]
fn transform_aabb_covers_a_rotated_unit_cube_conservatively() {
    let model = rotate(&Vec3::new(0.0, 1.0, 0.0), to_radians(45.0));
    let (min, max) = transform_aabb(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0), model);
    // True rotated half-extent along X/Z is sqrt(2) ~= 1.4142; Y is unchanged at 1.0.
    assert!(max.x() >= std::f32::consts::SQRT_2 - 1e-3);
    assert!(max.z() >= std::f32::consts::SQRT_2 - 1e-3);
    assert!((max.y() - 1.0).abs() < 1e-4);
    assert_eq!(min, -max); // symmetric cube, symmetric rotation about the origin
}

#[test]
fn is_visible_dispatches_sphere_and_aabb_the_same_as_frustum_methods() {
    let frustum = test_frustum(); // reuse Task 1's helper
    let sphere = LocalBounds::Sphere { center: Vec3::new(0.0, 0.0, 0.0), radius: 0.1 };
    let aabb = LocalBounds::Aabb { min: Vec3::new(-0.1, -0.1, -0.1), max: Vec3::new(0.1, 0.1, 0.1) };
    assert!(is_visible(&sphere, Mat4::IDENTITY, &frustum));
    assert!(is_visible(&aabb, Mat4::IDENTITY, &frustum));
    let far_away = crate::math::translate(&Vec3::new(1000.0, 0.0, 0.0));
    assert!(!is_visible(&sphere, far_away, &frustum));
    assert!(!is_visible(&aabb, far_away, &frustum));
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib culling:: -- --nocapture`
Expected: FAIL (compile error — `transform_sphere`/`transform_aabb`/`is_visible` not yet defined).

- [ ] **Step 3: Implement in `src/renderer/culling.rs`**

`transform_sphere`: new center = `model` applied to `center` as a point (homogeneous `w=1`); new radius = `radius * s_max`, where `s_max` is the largest of the 3 basis-column lengths of `model`'s upper-left 3x3 (column `i`'s length = `sqrt(get(0,i)^2 + get(1,i)^2 + get(2,i)^2)`, since `model` is row-major and multiplies column vectors — scaling a basis vector by `model` is exactly reading off its column). `transform_aabb`: transform all 8 local corners (`min`/`max` combinations) as points through `model`, then take the component-wise min/max of the 8 results — conservative and correct for any rotation, at the cost of looseness vs. a true oriented box (as the spec accepts). `is_visible` matches on `bounds`, transforms with the corresponding helper, and calls `frustum.intersects_sphere`/`intersects_aabb`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib culling::`
Expected: PASS, all culling:: tests (Task 1's 10 plus this task's 3).

- [ ] **Step 5: Commit**

```bash
git add src/renderer/culling.rs
git commit -m "feat(renderer): add conservative world-space bounding-volume transforms"
```

---

## Task 4: Wire culling into both render paths

**Files:**
- Modify: `src/renderer/scene.rs` (`Object` gains `#[derive(Copy, Clone, Debug)]`)
- Modify: `src/renderer/culling.rs` (`filter_visible` glue function)
- Modify: `src/renderer/mod.rs` (`VulkanRenderer`: new `visible_objects`/`culled_objects` fields; call `filter_visible` in `render_objects_with_text` after validation, before `frame_context.draw_frame`/the `emit_object_draws` stats re-walk — both now take the filtered list; `record_shadow_pass`'s caller keeps the original list)
- Modify: `src/renderer/headless.rs` (`HeadlessRenderer`: same two new fields, same call site in `render_frame_with_text`, same shadow-pass exception; new `visible_objects()`/`culled_objects()` accessor methods mirroring `scene_draw_calls()`/`scene_instances()`; also extend its existing `multi_mesh_rejects_invalid_handles_and_uploads_then_renders_again` test, see Step 1)
- Test: inline `#[cfg(test)] mod tests` in `src/renderer/culling.rs`; extended test in `src/renderer/headless.rs`

**Interfaces:**
- Consumes: Task 1's `Frustum`, Task 3's `is_visible`, Task 2's `LocalBounds`/`BoundingVolume`.
- Produces (used by Task 5 and Task 6): `pub(crate) fn filter_visible(objects: &[Object], view_proj: Mat4, owner: u64, meshes: &[StoredMesh]) -> Vec<Object>`; `VulkanRenderer::stats()`'s `RendererStats` will (Task 5) read `self.visible_objects`/`self.culled_objects`; `HeadlessRenderer::visible_objects() -> usize` / `culled_objects() -> usize`.

- [ ] **Step 1: Write the failing test**

`command.rs`'s own batching tests already prove a `StoredMesh` test fixture needs no real GPU — it's a plain struct with `Buffer::test_fixture(vk::Buffer::from_raw(..))` placeholders (see its local `stored_mesh(vertex_raw, index_raw, index_count)` helper). `filter_visible`/`resolve_mesh` never dereference the buffer handles, only check owner/slot identity and read `.bounds` — so this test is a fast, non-GPU-gated unit test, not a `#[ignore]`d one:

```rust
// in culling.rs's test module
fn stored_mesh_with_bounds(bounds: LocalBounds) -> mesh::StoredMesh {
    mesh::StoredMesh {
        vertex_buffer: Buffer::test_fixture(vk::Buffer::from_raw(0x1000)),
        index_buffer: Buffer::test_fixture(vk::Buffer::from_raw(0x1001)),
        index_count: 3,
        bounds,
    }
}

#[test]
fn filter_visible_keeps_order_and_drops_only_out_of_frustum_objects() {
    let owner = crate::renderer::handle::next_owner_id();
    let meshes = [stored_mesh_with_bounds(LocalBounds::Sphere {
        center: Vec3::new(0.0, 0.0, 0.0),
        radius: 0.1,
    })];
    let mesh_id = mesh::MeshId::new(owner, 0); // test-only construction, mirrors command.rs's own tests

    let near = Object { model: Mat4::IDENTITY, mesh: mesh_id, material: Material::default() };
    let far = Object {
        model: crate::math::translate(&Vec3::new(1000.0, 0.0, 0.0)),
        mesh: mesh_id,
        material: Material::default(),
    };
    let objects = [near, far, near]; // order matters: visible, culled, visible

    let view_proj = {
        let view = crate::math::look_at(&Vec3::new(0.0, 0.0, 5.0), &Vec3::new(0.0, 0.0, 0.0), &Vec3::new(0.0, 1.0, 0.0));
        let proj = crate::math::perspective(crate::math::to_radians(90.0), 1.0, 0.1, 100.0);
        proj * view
    };
    let visible = filter_visible(&objects, view_proj, owner, &meshes);
    assert_eq!(visible.len(), 2);
    // Both survivors are the "near" object, in original order -- the culled middle one is gone,
    // not reordered to the end.
    assert_eq!(visible[0].model, near.model);
    assert_eq!(visible[1].model, near.model);
}

#[test]
fn filtered_output_still_batches_into_one_instanced_draw() {
    // Review Focus: a culled object in the middle of an otherwise-contiguous same-mesh run must
    // not fragment the survivors into extra draw calls -- `filter_visible`'s output feeds
    // `command::emit_object_draws` exactly like an unfiltered list would.
    let owner = crate::renderer::handle::next_owner_id();
    let meshes = [stored_mesh_with_bounds(LocalBounds::Sphere {
        center: Vec3::new(0.0, 0.0, 0.0),
        radius: 0.1,
    })];
    let mesh_id = mesh::MeshId::new(owner, 0);
    let near = Object { model: Mat4::IDENTITY, mesh: mesh_id, material: Material::default() };
    let far = Object {
        model: crate::math::translate(&Vec3::new(1000.0, 0.0, 0.0)),
        mesh: mesh_id,
        material: Material::default(),
    };
    let view_proj = /* same as above */;
    let visible = filter_visible(&[near, far, near], view_proj, owner, &meshes);

    let white = vk::DescriptorSet::from_raw(0x10);
    let mut draw_calls = 0usize;
    let mut instances = 0usize;
    command::emit_object_draws(&visible, owner, &meshes, &[], white, vk::Buffer::null(), |cmd| {
        if let ObjectCommand::DrawIndexed { instance_count, .. } = cmd {
            draw_calls += 1;
            instances += instance_count as usize;
        }
    });
    assert_eq!(draw_calls, 1);
    assert_eq!(instances, 2);
}
```

Separately, extend `headless.rs`'s existing `multi_mesh_rejects_invalid_handles_and_uploads_then_renders_again` test (Review Focus: an invalid handle must still reject the frame even when that object sits outside the camera's frustum) with one more case alongside its existing two: `mesh_object(invalid, 1000.0)` (far outside `mesh_scenario_camera()`'s view) paired with `mesh_object(mesh, 0.0)`, asserting the same `Err(VulkanError::ValidationError(_))` — proving validation still runs on the full list before any filtering could have hidden the bad handle.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib culling:: -- --nocapture`
Expected: FAIL (compile error — `filter_visible` not yet defined; this task assumes Tasks 1-3 are already merged, so `StoredMesh.bounds`/`is_visible`/`Frustum` all already exist).

- [ ] **Step 3: Implement `filter_visible`, then wire both render paths**

`filter_visible` resolves each object's mesh via `mesh::resolve_mesh(object.mesh, owner, meshes).expect(...)` (same "already validated above" precedent `command::emit_object_draws`'s `resolve` closure uses), builds a `Frustum::from_view_proj(view_proj)` once, and collects into a `Vec<Object>` via `objects.iter().copied().filter(|object| is_visible(&resolved_bounds, object.model, &frustum))`, preserving iteration order by construction (a plain `filter`, no sort/reorder). In `mod.rs::render_objects_with_text`: after the existing validation loop and before the `frame_context.draw_frame(..., objects, ...)` call, compute `let visible = culling::filter_visible(objects, camera.proj * camera.view, self.owner_id, &self.meshes);` and pass `&visible` to that call AND to the later `emit_object_draws` stats re-walk (both currently pass `objects` — change both to `&visible`); set `self.visible_objects = visible.len(); self.culled_objects = objects.len() - visible.len();` immediately after. The shadow-pass recording earlier in the same function is untouched (still sees `objects`, not `visible`). Mirror the identical change in `headless.rs::render_frame_with_text`. Add `visible_objects: usize` / `culled_objects: usize` fields to both structs (zero-initialized in their constructors, next to `scene_draw_calls`/`scene_instances`), and `pub(crate) fn visible_objects(&self) -> usize` / `culled_objects(&self) -> usize` accessors on `HeadlessRenderer` only (mirrors `scene_draw_calls()`/`scene_instances()`; `VulkanRenderer`'s equivalent exposure is `stats()`, wired in Task 5).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo build --all-targets` (confirms every `draw_frame`/`emit_object_draws` call site compiles against the filtered list) `&& cargo test --all-targets` (the new `filter_visible` test needs no GPU and runs in the default suite; confirms nothing else regressed either).
Expected: build succeeds; all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/renderer/scene.rs src/renderer/culling.rs src/renderer/mod.rs src/renderer/headless.rs
git commit -m "feat(renderer): filter objects outside the camera frustum before draw submission"
```

---

## Task 5: Diagnostic overlay counts

**Files:**
- Modify: `src/renderer/diagnostics.rs` (`RendererStats` gains `visible_objects`/`culled_objects`; `Diagnostics::format` appends them to the `Scene:` line)
- Modify: `src/renderer/mod.rs` (`VulkanRenderer::stats()` populates the two new fields from `self.visible_objects`/`self.culled_objects`)
- Test: `src/renderer/diagnostics.rs`'s existing `#[cfg(test)] mod tests`

**Interfaces:**
- Consumes: Task 4's `VulkanRenderer.visible_objects`/`culled_objects` fields.
- Produces: nothing further downstream — this is the user-visible end of the feature.

- [ ] **Step 1: Update the existing format test to the new shape, watch it fail**

Extend `formats_explicit_camera_metrics_and_unavailable_timing`'s `stats` literal with `visible_objects: 4, culled_objects: 1,` and add `"4/5 objects (1 culled)"` to its list of `expected` substrings the formatted string must contain.

Run: `cargo test --lib diagnostics:: -- --nocapture`
Expected: FAIL (compile error — `RendererStats` has no `visible_objects`/`culled_objects` field yet).

- [ ] **Step 2: Run to confirm the failure is exactly the missing fields**

(Same command as above — this plan's Step 1/Step 2 are combined here since the edit and the compile-error check are the same action for a struct-literal change.)

- [ ] **Step 3: Implement**

Add `pub visible_objects: usize` / `pub culled_objects: usize` to `RendererStats` (next to `scene_instances`). In `Diagnostics::format`, change the `Scene: {draws} draws | {instances} instances | {indices} indices` segment to append `" | {visible}/{total} objects ({culled} culled)"` where `total = stats.visible_objects + stats.culled_objects`. In `mod.rs`'s `stats()`, add `visible_objects: self.visible_objects, culled_objects: self.culled_objects,` to the constructed `RendererStats`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib diagnostics::`
Expected: PASS, including the updated test.

- [ ] **Step 5: Commit**

```bash
git add src/renderer/diagnostics.rs src/renderer/mod.rs
git commit -m "feat(diagnostics): show visible/culled object counts in the overlay"
```

---

## Task 6: Headless GPU acceptance (count-based, no new golden)

**Files:**
- Modify: `src/renderer/headless.rs` (one new `#[ignore]`d test in its existing `#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: Task 4's `HeadlessRenderer::visible_objects()`/`culled_objects()`, Task 2's `create_mesh`/default `BoundingVolume`.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
#[ignore = "needs a real Vulkan driver"]
fn frustum_culling_drops_only_the_out_of_view_object_and_matches_its_absence_in_pixels() {
    let mut renderer = HeadlessRenderer::new_empty(MULTI_MESH_EXTENT).unwrap(); // reuse existing fixture constant
    let (vertices, indices) = lit_untextured_cube();
    let mesh = renderer.create_mesh(&vertices, &indices).unwrap();
    let camera = mesh_scenario_camera(); // reuse existing helper
    let light = DirectionalLight::default();

    let in_view = mesh_object(mesh, 0.0); // reuse existing helper -- known to render inside this camera's frustum
    let far_away = Object { model: crate::math::translate(&Vec3::new(1000.0, 0.0, 0.0)), ..in_view };

    let with_far_object = renderer
        .render_frame(&[in_view, far_away], camera, &light, &[])
        .unwrap();
    assert_eq!(renderer.visible_objects(), 1);
    assert_eq!(renderer.culled_objects(), 1);
    assert_eq!(renderer.scene_instances(), 1);

    let without_far_object = renderer
        .render_frame(&[in_view], camera, &light, &[])
        .unwrap();
    assert_eq!(
        with_far_object, without_far_object,
        "a culled object must contribute nothing -- identical to it never having been submitted"
    );
    assert_eq!(renderer.validation_error_count(), 0);
}
```

Confirm `mesh_object`/`mesh_scenario_camera`/`MULTI_MESH_EXTENT` are the actual existing helper names in this test module (seen in `multi_mesh_different_geometry_matches_golden`) before finalizing — adjust names if they differ.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib headless:: -- --ignored frustum_culling_drops_only_the_out_of_view_object`
Expected: FAIL before Task 4/5 land in the same branch — passes immediately once this task runs after them, since no new production code is needed here, only the test itself. (If run in isolation before Tasks 1-5 are merged, it fails to compile for the same reasons those tasks' own tests do.)

- [ ] **Step 3: N/A — no production code in this task**

This task adds only a test; the behavior it checks was implemented in Tasks 2 and 4.

- [ ] **Step 4: Run test to verify it passes**

Run (on a machine with a real Vulkan driver): `cargo test --lib headless:: -- --ignored frustum_culling_drops_only_the_out_of_view_object`
Expected: PASS. Then run the full ignored suite to confirm zero regressions: `cargo test -- --ignored`.

- [ ] **Step 5: Commit**

```bash
git add src/renderer/headless.rs
git commit -m "test(headless): add GPU acceptance test for frustum culling counts"
```

---

## Task 7: Quality gates, spec Outcome, ROADMAP, manual verification

**Files:**
- Modify: `specs/022-frustum-culling.md` (`## Outcome` section; `**Status**` line)
- Modify: `ROADMAP.md` (check off the Phase 3 "Frustum culling" item)

- [ ] **Step 1: Run the full quality-gate suite**

Run: `cargo fmt --all -- --check && cargo clippy --all-targets --all-features -- -D warnings && cargo build --all-targets && cargo test --all-targets`
Expected: all four pass clean (zero warnings), per `CLAUDE.md`'s Quality gates section.

- [ ] **Step 2: Manual verification** [human]

Run: `cargo run --example cube` (or `model`), press F3 to show the overlay, move the free-fly camera so part of the scene leaves view, and confirm the overlay's `N/M objects (K culled)` segment rises as the camera turns away and falls back as it turns back, with no visible popping of objects still partially in view.

- [ ] **Step 3: Fill in `## Outcome` in `specs/022-frustum-culling.md`**

Summarize what was built against each of the spec's three "Open questions" (plane-extraction convention used, confirmed via Task 1's behavioral tests; `Object` made `Copy`/`Clone` rather than index/mask-based filtering; culling applied to the flat object list before spec 016's batching, confirming `command.rs` needed no changes) and note the test-plan correction made before implementation (count-based acceptance instead of a new golden, since GPU clipping already makes culled and clipped-but-submitted objects pixel-identical). Update `**Status**` to `Implemented; unit tests and real-hardware GPU acceptance verified on <device> (<date>).` once Task 6's ignored tests have actually been run on real hardware.

- [ ] **Step 4: Check off the ROADMAP item**

In `ROADMAP.md`'s Phase 3 list, change `- [ ] **Frustum culling**: basic visibility culling before draw submission` to `- [x] **Frustum culling**: ...` (keep the existing description text, just flip the checkbox, matching how spec 021's completion updated the Material system line).

- [ ] **Step 5: Commit**

```bash
git add specs/022-frustum-culling.md ROADMAP.md
git commit -m "docs(spec): record spec 022 outcome; check off frustum culling in ROADMAP"
```
