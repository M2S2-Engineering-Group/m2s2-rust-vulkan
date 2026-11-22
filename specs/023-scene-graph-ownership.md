# 023: Scene graph ownership (tank-turret example)

**Status**: Done. Implemented and human-verified (quality gates and a fourth, passing playtest round
— see Outcome).
**Roadmap item**: Phase 3 "Scene graph: hierarchical transforms — likely belongs to the *caller*,
not this library, given the no-ownership architecture; decide explicitly and document it rather
than let it default."
**Dependencies**: Spec 007's `Object`/push-constant model matrices; spec 008's diagnostic overlay
(`Diagnostics`/`TextDraw`); spec 020's `model::load_gltf`; spec 021's `Material`. All implemented
and merged; this spec adds no new renderer API and no new example-facing API, but see the
`src/model.rs` note below (added during implementation, after design-time security clearance) — one
narrow, internal loader relaxation, not a public signature or shape change.

## Goal

Make the roadmap's deferred decision explicit and prove it with a working example, rather than
leaving the line unchecked indefinitely. The decision: hierarchical/parent-child transform
composition is the *caller's* responsibility, not the library's. The existing
`render_objects`/`render_objects_with_text` API — a flat `&[Object]`, each with its own already-
world-space `model: Mat4` (`src/renderer/scene.rs`'s `Object { model, mesh, material }`) — is
sufficient as-is for a real hierarchical scene; no new library type is needed.

`examples/tank.rs` is the proof point: a drivable tank with a 3-level hierarchy (chassis → turret →
barrel) composed entirely in example code, each frame, before handing a flat `Vec<Object>` to
`render_objects_with_text` exactly like `examples/model.rs` and `examples/cube.rs` already do.

The asset is Quaternius' "Tank" model, CC0/public-domain, sourced from Poly Pizza
(https://poly.pizza/m/jWS1CLA0RO; direct glb at
https://static.poly.pizza/52977e64-f4b3-4845-9d44-fe50ec8154e3.glb). It is committed at
`examples/assets/tank/tank.glb`, loaded with the existing `model::load_gltf` (spec 020). **Amendment,
made during implementation**: this asset's mesh primitives (`Tank_body`, `Tank_Turret`, `Tank_Gun`,
and the ignored track meshes alike) carry no `TEXCOORD_0` attribute at all — the asset has no UVs
because it has no textures. `src/model.rs`'s `load_mesh` previously treated a missing `TEXCOORD_0` as
a hard error (`VulkanError::Other("primitive is missing TEXCOORD_0")`), so `load_gltf` could not load
this file at all. See the new Non-goals carve-out and Interactions entry below for the scoped fix.
`examples/assets/mecha_ziu/` (spec 020's asset directory) currently contains only
`MechaZiu.glb`, with no license/provenance file alongside it — there is no existing convention to
follow here. This spec establishes one: a `examples/assets/tank/LICENSE.txt` recording the CC0
license and the Poly Pizza source URL above.

The source glTF has already been inspected: `Tank_body`, `Tank_Turret`, and `Tank_Gun` are three
*flat sibling* mesh nodes under an identity root — not already parent/child in the file — plus
unused `TankTrack*.L`/`TankTrack*.R` bone-chain nodes and a `TankArmature` node this spec ignores
entirely. Each of the three meshes' vertex positions are stored centered near that part's own
pivot, with the node's own `translation` giving that pivot's position in the shared root space:
`Tank_Turret`'s translation is the turret's yaw pivot in chassis-local space, and `Tank_Gun`'s
translation minus `Tank_Turret`'s translation is the barrel's pitch pivot relative to the turret.

## Non-goals

- Track animation or skinning. The `TankTrack*.L`/`TankTrack*.R` and `TankArmature` nodes are
  ignored entirely — their meshes (if any) are simply never turned into `Object`s.
- Physics, collision, or gameplay terrain. **Amended after playtest**: a flat, static checkerboard
  ground quad was added as a fixed-world visual reference (see Interactions) — it exists solely so a
  human watching the example can perceive the chassis translating/rotating at all (a rigidly-following
  chase camera makes that motion otherwise imperceptible, see the corrected "Chase camera" entry
  below); it has no collision, no height query, and nothing else in the scene reacts to it. This
  Non-goal still rules out anything beyond that: no physics simulation, no collision detection, no
  heightmap/navigable terrain system.
- Any *public* API change — no new type, function, method, or signature change, and no change to
  `LoadedMesh`'s field shape. The one `src/model.rs` change this spec makes (see Interactions) is a
  purely internal relaxation of `load_mesh`'s attribute handling, not a public contract change.
- A generalized `SceneNode`/`SceneGraph`/transform-hierarchy type anywhere in `src/`, or even as a
  reusable example helper. Hierarchy composition stays inline, local, and specific to
  `examples/tank.rs`, by design — the whole point is proving this is the caller's problem to solve
  however it wants, not the library's.
- An additional library-level camera type. The chase camera is view-matrix math inline in the
  example, the same pattern as `examples/cube.rs`'s and `examples/model.rs`'s free-fly camera.
- A free-fly camera in this example. Unlike `cube.rs`/`model.rs`, WASD and the arrow keys are fully
  claimed by chassis/turret/barrel control; there is no decoupled look/move camera input.
- Any change to `load_gltf`'s signature or `LoadedMesh`'s public shape. `LoadedMesh` carries no node
  name (spec 020 never surfaced one), so the example selects `Tank_body`/`Tank_Turret`/`Tank_Gun` out
  of `loaded.meshes` by fixed index, determined once by inspecting the asset — not by parsing glTF
  node names at runtime.

## Public API

None. This spec adds no public types, functions, or methods, and no public signature changes —
only a new example, `examples/tank.rs`, plus its asset under `examples/assets/tank/`, and two
internal behavior changes inside `src/model.rs` (both affect only the private `load_mesh`/
`visit_node`, never `load_gltf`'s signature or `LoadedMesh`'s public field shape):

1. A primitive missing `TEXCOORD_0` now gets a default UV of `[0.0, 0.0]` per vertex *only when its
   material resolves no `base_color_texture`*; a textured primitive missing `TEXCOORD_0` still
   hard-errors exactly as before (corrected post-security-review, see Interactions).
2. A mesh with more than one primitive is no longer rejected: `load_mesh` now returns one
   `LoadedMesh` per primitive (same shared `world_transform`), and `visit_node` extends `meshes` with
   all of them instead of pushing a single one (see Interactions, "multi-primitive relaxation").

Every asset that already had exactly one primitive per mesh and `TEXCOORD_0` present (e.g.
`examples/assets/mecha_ziu/MechaZiu.glb`) is unaffected by either change — both are purely additive
to what the loader previously rejected. Every renderer call the example makes (`create_mesh`,
`create_texture`, `set_directional_light`, `render_objects_with_text`, `stats`) already exists.

## Vulkan objects

None. No new `Vk*` object, descriptor, pipeline, or shader change. The example renders through the
existing scene pipeline exactly as `examples/model.rs` does.

## Interactions

- **`src/model.rs::load_mesh`'s `TEXCOORD_0` relaxation, corrected post-security-review**: this
  chosen asset's mesh primitives have no `TEXCOORD_0` attribute at all, so the existing
  `reader.read_tex_coords(0).ok_or_else(|| VulkanError::Other("primitive is missing
  TEXCOORD_0".to_string()))?` made `load_gltf` return `Err` before reaching any of the three meshes
  this spec needs. A first draft of this fix defaulted every missing `TEXCOORD_0` unconditionally to
  `[0.0, 0.0]`; the design-time security gate correctly objected that `load_mesh` is a general-purpose
  public code path, not scoped to this one asset, and an unconditional default would make a *future*
  textured-but-UV-less primitive silently render wrong (sampled at one UV corner) instead of failing
  loudly. **Corrected design**: check whether the primitive's material actually resolves a
  `base_color_texture` *before* deciding how to handle a missing `TEXCOORD_0` —
  - texture present + `TEXCOORD_0` missing → unchanged behavior, still a hard `Err("primitive is
    missing TEXCOORD_0")` (a real texture needs real UVs; this path is unreachable for safe loading,
    not relaxed at all).
  - texture absent + `TEXCOORD_0` missing → new behavior, default every vertex's UV to `[0.0, 0.0]`
    (never reaches a sampler, since there is no texture to sample).
  - `TEXCOORD_0` present → unchanged in both cases, read normally.

  This tank asset's three meshes (and its ignored track meshes) all fall in the texture-absent branch
  (confirmed: no `images`/`textures` arrays in the glTF at all, only per-material `baseColorFactor`),
  so they load successfully under the corrected design, same as the overly-broad first draft would
  have — the correction only changes behavior for the texture-present+no-UV case, which this asset
  never hits. An asset that already has `TEXCOORD_0` (e.g. Mecha-Ziu's) is byte-for-byte unaffected
  either way. `LoadedMesh`'s field shape and `load_gltf`'s signature are unchanged.
- **`src/model.rs::load_mesh`'s multi-primitive relaxation, second amendment found during
  implementation**: beyond the `TEXCOORD_0` gap above, `Tank_body` has 5 primitives and
  `Tank_Turret` has 3 — genuinely different-colored sub-parts (each with its own material/
  `baseColorFactor`), not export cruft. `load_mesh` currently hard-rejects any mesh with more than
  one primitive (`"mesh has more than one primitive; only exactly one is supported"`), so only the
  single-primitive `Tank_Gun` loads today. Decided (over two smaller alternatives — merging
  primitives into one flat-tinted `LoadedMesh`, or swapping to a simpler single-primitive asset): keep
  every sub-part's real color by changing the node→mesh cardinality from 1:1 to 1:N.
  - `load_mesh`'s signature changes from `fn load_mesh(mesh: &Mesh, world_transform: Mat4, ctx: &mut
    LoadContext) -> Result<LoadedMesh>` to `-> Result<Vec<LoadedMesh>>`: instead of taking exactly one
    primitive and erroring on a second, it iterates **every** primitive of the mesh, building one
    `LoadedMesh` per primitive, **all sharing the same `world_transform`** (the node's, unchanged) but
    each with its own geometry/material drawn from its own primitive. **The existing zero-primitives
    guard is preserved exactly as-is, independent of this change**: `load_mesh` still checks
    `mesh.primitives().next().is_none()` first and returns `Err("mesh has no primitives")` before any
    per-primitive iteration begins, so a malformed/adversarial mesh entry with an empty `primitives`
    array still fails loudly — it can never silently produce an empty `Vec<LoadedMesh>` and let
    `load_gltf` return `Ok` with missing geometry (round-2 security objection, addressed).
  - `visit_node`'s call site (`src/model.rs:77`) changes from `meshes.push(load_mesh(&mesh, world,
    ctx)?);` to `meshes.extend(load_mesh(&mesh, world, ctx)?);` — primitives of one node are pushed
    contiguously, in primitive-array order, before the next node is visited. This is the only call
    site; no other code constructs a `LoadedMesh`.
  - **`LoadedMesh`'s own field shape is unchanged** — this is still not a public API/shape change, as
    required by this spec's Non-goals; what changes is how many `LoadedMesh` values one node produces,
    not what fields any one of them has. `load_gltf`'s signature is also unchanged.
  - **Consequence for the example**: the single mesh-index constants this spec originally assumed
    (one per part) become `CHASSIS_MESH_RANGE`/`TURRET_MESH_RANGE`/`GUN_MESH_RANGE` (see Open
    questions, resolved below) — contiguous index *ranges* into `loaded.meshes` rather than single
    indices — e.g. chassis = however many contiguous entries `Tank_body`'s 5 primitives produced,
    turret = `Tank_Turret`'s 3, gun = `Tank_Gun`'s 1 — determined the same way as before, by inspecting
    the real `load_gltf` output (vertex counts/`world_transform` per entry), not assumed from the raw
    glTF numbers. The per-frame `Vec<Object>` built in `## Interactions` below is no longer exactly 3
    `Object`s; it's one `Object` per primitive (likely 9: 5 + 3 + 1), **every** chassis-range `Object`
    using the single computed `chassis_world` matrix, every turret-range `Object` using
    `turret_world`, and the one gun `Object` using `gun_world` — still exactly three *transform*
    values, just shared across more than one `Object` each. This still demonstrates the same point
    (a caller composing `Object`s against a small set of hierarchy matrices), now also showing that
    more than one mesh can legitimately share one computed world transform.
- **Asset selection**: at startup, `model::load_gltf(&asset_path)` returns `LoadedModel { meshes,
  textures }` as usual. Per the multi-primitive relaxation above, the example selects three
  contiguous *ranges* into `loaded.meshes` — `CHASSIS_MESH_RANGE`, `TURRET_MESH_RANGE`,
  `GUN_MESH_RANGE` (a `Range<usize>` each, `GUN_MESH_RANGE` happening to have length 1) —
  corresponding to all of `Tank_body`'s primitives, all of `Tank_Turret`'s, and `Tank_Gun`'s single
  one respectively, established once by inspecting the actual loaded output's vertex counts and
  `world_transform`s; every other `LoadedMesh` (the track/armature nodes) is simply never read. One
  `create_mesh` call per selected `LoadedMesh` (one per primitive, so potentially several per range)
  yields its own `MeshId`; textures/materials wire up exactly as in `examples/model.rs`'s loop, each
  pulling its own `base_color_factor` from its own primitive/material.
- **Deriving the hierarchy offsets, and a part-local correction factor** (once, at startup, from data
  `load_gltf` already computed — no new parsing). Correction, found during implementation by printing
  the real loaded matrices (not assumed from the raw node-translation numbers alone, per this spec's
  own Open Questions): every selected `LoadedMesh`'s baked `world_transform` is **not** a pure
  translation — its upper-left 3×3 block is an identical, non-trivial uniform ×100 scale composed
  with a −90° rotation about X (an FBX→glTF import artifact; each mesh's raw vertex positions are
  authored in that small pre-scale/rotate local space, bounding boxes ~0.07 units across). Confirmed
  identical across `Tank_body`/`Tank_Turret`/`Tank_Gun`'s `world_transform`s, so it's extracted once
  as `PART_LOCAL_CORRECTION: Mat4` — that shared 3×3 block with translation zeroed, read from any one
  selected `LoadedMesh`'s `world_transform` (e.g. `loaded.meshes[GUN_MESH_RANGE.start]`'s). The
  *translation* component is unaffected by this (translation is additive, independent of the 3×3
  block) — so the pivot-offset derivation below, which only ever reads translation, is unaffected and
  needs no correction itself: every `LoadedMesh` within one range shares that range's node's
  `world_transform` (same node, different primitives — see the multi-primitive relaxation above), so
  any one entry in `CHASSIS_MESH_RANGE`/`TURRET_MESH_RANGE` can be read for that range's pivot
  translation in root space. `turret_offset = translation(turret_world_transform)` (chassis-local,
  since chassis is also at the root) and `gun_offset_from_turret = translation(gun_world_transform) -
  translation(turret_world_transform)`. These two `Vec3`s plus `PART_LOCAL_CORRECTION` are computed
  once and kept for the life of the example; every selected `LoadedMesh`'s own baked `world_transform`
  is otherwise discarded in favor of the per-frame composition below.
- **Per-frame hierarchy composition** (the scene-graph proof point), using `src/math.rs`'s
  `translate`/`rotate`/`Mat4`. The pivot chain itself carries no correction — it's purely the
  hierarchy's parent-child relationship:
  - `chassis_pivot = translate(&chassis_pos) * rotate(&Vec3::new(0.0, 1.0, 0.0), chassis_heading)`
  - `turret_pivot = chassis_pivot * translate(&turret_offset) * rotate(&Vec3::new(0.0, 1.0, 0.0), turret_yaw)`
  - `gun_pivot = turret_pivot * translate(&gun_offset_from_turret) * rotate(&Vec3::new(1.0, 0.0, 0.0), gun_pitch)`
    — pitches about local **X**. This flipped twice during implementation, and both flips trace to
    the same rule: pitch must rotate about whichever axis is *perpendicular* to the barrel's current
    forward direction and to world up, never about the forward axis itself (that degenerates into an
    invisible roll). First pass: `PART_LOCAL_CORRECTION`'s −90° rotation about X leaves the barrel's
    long axis (raw local X) pointing along X — so pitch needed to be about **Z** (`rotate(&Vec3::new
    (0.0,0.0,1.0), gun_pitch)`), not X. Second pass, after the model-forward-alignment amendment
    below added a further `rotate(Y, 90°)` *inside* `PART_LOCAL_CORRECTION`: that extra rotation
    carries the barrel's long axis from X onto **Z** (`rotate(Y,90)` maps `(1,0,0)` to `(0,0,-1)`),
    so the Z-axis pitch from the first pass became the new degenerate case, and X — perpendicular to
    the now-Z-aligned barrel and to world Y — is what's actually correct post-amendment. A human
    playtest caught this the second time (reported as "the barrel rotates around its Z-axis, which
    is incorrect"), the same way the first Z-axis fix was reasoned out mathematically rather than
    observed — this spec's own math wasn't re-checked for consistency against the later alignment
    amendment until the playtest forced it.

  `chassis_pos`/`chassis_heading` are simulation state driven by input, not loaded from the asset.
  `PART_LOCAL_CORRECTION` is applied only as the innermost factor on each **leaf** `Object.model` —
  the matrix that actually transforms a part's own raw mesh vertices — not on the pivot chain above,
  since the correction is specific to how each part's own geometry was authored, not to the
  hierarchy's parent-child math. One `Object { mesh, model, material }` is built per selected
  `LoadedMesh`: every `Object` from a `CHASSIS_MESH_RANGE` entry (confirmed indices `1..6`, 5 entries)
  uses `model: chassis_pivot * PART_LOCAL_CORRECTION`, every `TURRET_MESH_RANGE` entry (confirmed
  `8..11`, 3 entries) uses `model: turret_pivot * PART_LOCAL_CORRECTION`, and `GUN_MESH_RANGE`'s one
  entry (confirmed `0..1`) uses `model: gun_pivot * PART_LOCAL_CORRECTION`. All 9 resulting `Object`s
  are pushed into one flat `Vec<Object>` and passed to `render_objects_with_text(&objects, camera,
  text)` exactly as `examples/model.rs` already does — this flat call, unmodified, is the proof that
  the existing API needed no change to carry a hierarchical scene, even with more than one mesh
  sharing a given level's transform and a shared part-local correction factor.
- **Chase camera, corrected after manual playtest**: `camera_world_pos = chassis_pos +
  CHASE_CAMERA_WORLD_OFFSET`, always looking at `chassis_pos` via `look_at(&camera_world_pos,
  &chassis_pos, &Vec3::new(0.0, 1.0, 0.0))`. An earlier draft rotated the offset by `chassis_pivot`
  (`chassis_pivot * CHASE_CAMERA_LOCAL_OFFSET`), so the camera spun around the chassis in lockstep
  with `chassis_heading` — the human playtester reported this as "the tank does not move," which
  traces to a real geometric fact, not a rendering bug: a camera rigidly attached to (and co-rotating
  with) its target's own frame can never show that target translating or turning, because camera and
  target move together and their on-screen relative appearance is frame-invariant under any
  `chassis_pos`/`chassis_heading` change — only the turret/gun's *extra* rotation on top of the
  chassis frame was ever visible. Corrected design follows only `chassis_pos` (translation), not
  `chassis_pivot` (rotation), so the offset stays fixed in world space — behind along world Z,
  looking down the Z axis at the tank, re-aiming via `look_at` every frame rather than spinning with
  heading. This makes chassis turning visible (the tank's silhouette now rotates relative to a
  world-fixed camera); driving straight along the camera's own sightline with no world-fixed
  reference geometry (ground plane, grid) in the scene may still read as subtle, which is a separate,
  known limitation of any camera whose position is `target_pos + constant_offset` — not something
  this correction addresses, and out of scope unless asked for.
- **Controls**, read via the same held-key/`Event::WindowEvent` pattern as `examples/cube.rs`'s
  `CameraInput`, with named tuning constants (no inline literals):
  - `W`/`S`: drive `chassis_pos` forward/back along `chassis_heading` at `CHASSIS_MOVE_SPEED` (world
    units/second).
  - `A`/`D`: turn `chassis_heading` at `CHASSIS_TURN_SPEED` (radians/second).
  - `Left`/`Right` arrows: yaw `turret_yaw` relative to the chassis at `TURRET_YAW_SPEED`
    (radians/second); free 360°, no clamp (wraps naturally through `rotate`'s trig).
  - `Up`/`Down` arrows: pitch `gun_pitch` relative to the turret at `BARREL_PITCH_SPEED`
    (radians/second), clamped each frame to `[to_radians(BARREL_MIN_PITCH_DEG),
    to_radians(BARREL_MAX_PITCH_DEG)]` with `BARREL_MIN_PITCH_DEG = -10.0` and
    `BARREL_MAX_PITCH_DEG = 20.0` (10° depression, 20° elevation).
  - `R`: resets `chassis_pos`/`chassis_heading`/`turret_yaw`/`gun_pitch` to their initial values,
    mirroring `cube.rs`/`model.rs`'s `KeyCode::KeyR` reset pattern.
  - `F3`: toggles the diagnostics overlay, reusing `Diagnostics`/`TextDraw` and `renderer.stats()`
    exactly as `cube.rs`/`model.rs` already do — no change to spec 008's overlay.
  - Frame-delta handling reuses the existing `MAX_CAMERA_DELTA`-style clamp (named here
    `MAX_INPUT_DELTA`) so a stall or focus loss can't impart a huge single-frame move/turn.
- **`examples/assets/tank/`**: `tank.glb` plus `LICENSE.txt` recording the CC0 license and the Poly
  Pizza source URL (https://poly.pizza/m/jWS1CLA0RO). Asset lookup is anchored via
  `env!("CARGO_MANIFEST_DIR")`, matching `examples/model.rs`'s existing pattern, not a bare relative
  path dependent on the caller's working directory.
- **Model-forward alignment, added after playtest**: at `chassis_heading = 0`, the rendered hull's
  visual nose did not face world `+Z` (the movement/camera convention's "forward") — it faced along
  the asset's own corrected-local X instead, a mismatch between the physics convention this example
  chose and the asset's authored orientation. Determined from `Tank_Gun`'s own vertex data (not
  guessed): its local bounding box is sharply asymmetric along X, extending almost entirely toward
  `-X` from its pivot — i.e. `-X` is the muzzle direction, in both the mesh's raw local space and
  after `PART_LOCAL_CORRECTION` (whose rotation is about X, which leaves the X component's sign
  unchanged). A fixed `rotate(Y, 90°)` maps that `-X` muzzle direction to `+Z`. Folded once into
  `PART_LOCAL_CORRECTION` itself (rather than a separate factor), so chassis/turret/gun all align
  identically — the turret faces the same way as the chassis at `turret_yaw = 0`, and the gun points
  the same way at `turret_yaw = 0, gun_pitch = 0`, matching a real tank's unrotated turret/gun.
  **Correction, from a second playtest screenshot**: folding the alignment into
  `PART_LOCAL_CORRECTION` alone rotated each part's *geometry* but left `turret_offset`/
  `gun_offset_from_turret` — the vectors that *place* a child relative to its parent — in the
  pre-alignment frame, so the turret rendered shifted toward one corner of the hull and the barrel
  crossed diagonally over the top of the vehicle instead of pointing forward off it: the places were
  still correct relative to the *unaligned* chassis, but the chassis itself had rotated out from
  under them. Fixed by rotating both offset vectors by the same `rotate(Y, 90°)` once, via a new
  `rotate_direction(m, v)` helper (`m * Vec4::new(v.x, v.y, v.z, 0.0)`, dropping translation since
  it's a direction, not a point) — the standard `R * translate(t) = translate(R*t) * R` identity
  guarantees this keeps `turret_pivot`/`gun_pivot`'s existing formulas (`chassis_pivot *
  translate(offset) * rotate(Y, yaw)`, unchanged) mathematically equivalent to rotating the *entire*
  parent-plus-offset rigid relationship by the alignment, not just the leaf geometry. The barrel's
  pitch-axis reasoning two paragraphs below is unaffected by this — it concerns only how
  `PART_LOCAL_CORRECTION` interacts with `gun_pivot`'s own rotation, independent of where the
  offsets place things.
- **Ground reference quad, added after playtest**: a flat, static checkerboard quad (one `Object`,
  `model: Mat4::IDENTITY`, pushed into the same flat `Vec<Object>` as the chassis/turret/gun —
  constructed once before the frame loop, not rebuilt per frame, since it never moves) spanning
  `-60..60` on X and Z at a fixed height comfortably below the tank's measured bounding box, textured
  with a procedurally generated checkerboard (same technique as `examples/cube.rs`'s existing ground
  quad: one quad, one checker texture spanning its full `[0,1]` UV range once — no tiling, since the
  sampler is `CLAMP_TO_EDGE`). Exists purely as a fixed-world visual reference; see the corrected
  "Chase camera" entry above for why a rigidly-following camera needs one to show chassis motion at
  all. No collision, no gameplay interaction — see the amended Non-goals entry.

## Test plan

This is primarily an example, not library code, but both `src/model.rs` amendments above need their
own unit coverage since they're real (if narrow) changes to existing loader behavior:

- `src/model.rs`: extend/replace the existing `primitive_missing_texcoord_is_rejected` test (or add
  a sibling) to cover both branches of the corrected `TEXCOORD_0` design — (a) a texture-less
  primitive missing `TEXCOORD_0` now succeeds, with every vertex's UV equal to `[0.0, 0.0]`; (b) a
  primitive whose material has a `base_color_texture` but is missing `TEXCOORD_0` still returns the
  original `Err("primitive is missing TEXCOORD_0")`. This directly pins the security gate's required
  fix (the texture-present case must still fail loudly) with a regression test, not just prose.
- `src/model.rs`: a new test for the multi-primitive relaxation — a mesh with N primitives (N > 1,
  each with a distinct material/`baseColorFactor`) now produces exactly N `LoadedMesh` entries from
  `load_gltf`'s output, all sharing one `world_transform`, each with its own distinct `base_color`
  matching its own primitive's material, in primitive-array order. Also confirm the pre-existing
  single-primitive case (one primitive per mesh) still produces exactly one `LoadedMesh`, unchanged —
  the old `mesh_with_two_primitives_is_rejected`-style test (previously asserting an `Err` containing
  `"more than one primitive"`) is replaced by this success-case test, since that behavior is no
  longer an error.
- `src/model.rs`: a regression test confirming the pre-existing zero-primitives guard survives the
  refactor unchanged — a mesh with an empty `primitives` array still yields `Err("mesh has no
  primitives")`, not an empty, silently-dropped `Vec<LoadedMesh>` (round-2 security objection).
- `cargo build --examples`: catches drift between the example and the current library API (the same
  purpose this command already serves for every other example — see `CLAUDE.md`'s Commands list).
- Manual, interactive verification `[human]`: launch `cargo run --example tank` and confirm (a) the
  turret yaws independently of the chassis heading when driving and turning simultaneously, (b) the
  barrel pitches independently of the turret and visibly stops at its clamp in both directions, and
  (c) the chase camera follows smoothly, swinging around as the chassis turns, with no popping or
  lag that looks broken. An agent-only harness with no GPU/display cannot perform this check itself
  and must rely on the user running it and reporting back, the same limitation noted in specs
  007/008/020/022's own Outcomes for their respective visual-only acceptance criteria.

## Open questions

- Exact numeric tuning for `CHASSIS_MOVE_SPEED`/`CHASSIS_TURN_SPEED`/`TURRET_YAW_SPEED`/
  `BARREL_PITCH_SPEED` and `CHASE_CAMERA_LOCAL_OFFSET` — pick values during implementation that read
  comfortably at the asset's actual scale (determine that scale from the loaded mesh's bounding
  extent, the same way `examples/model.rs`'s `MOVE_SPEED` comment and `LOOK_AT_TARGET` were sized
  against Mecha-Ziu's bounding box).
- Whether `Tank_body`/`Tank_Turret`/`Tank_Gun` are truly the only three mesh-bearing *nodes* besides
  the ignored track/armature set — resolved during implementation: yes, but (per the multi-primitive
  amendment above) they expand to 5/3/1 `LoadedMesh` entries respectively once each primitive is
  counted, not 3 single entries. Confirm the exact contiguous ranges by loading the asset and
  enumerating `loaded.meshes.len()` plus each entry's vertex count/`world_transform` during
  implementation, before hardcoding `CHASSIS_MESH_RANGE`/`TURRET_MESH_RANGE`/`GUN_MESH_RANGE`.
- Whether the chosen pitch-clamp sign convention (`gun_pitch` positive = elevation or depression)
  matches `rotate(&Vec3::new(1.0, 0.0, 0.0), angle)`'s actual rotation direction for this asset's
  barrel orientation, or needs a sign flip — verify visually during implementation rather than
  assuming.

## Objections

- `specs/023-scene-graph-ownership.md`'s "`src/model.rs::load_mesh`'s `TEXCOORD_0` relaxation" bullet
  (and the matching `## Public API` amendment), targeting `src/model.rs:123-127`: the described fix
  defaults a missing `TEXCOORD_0` to `[0.0, 0.0]` unconditionally, with its sole safety justification
  being "every `Object` this example builds uses `Material { texture: None, .. }`" — but `load_mesh`
  has no code-level gate tying the default to `texture` actually being `None`. Texture resolution
  (`pbr.base_color_texture()`, line 172-179) happens *after* the UV read and is never consulted when
  deciding whether to error vs. default. Because `load_gltf`/`load_mesh` are general-purpose public
  functions (not scoped to the tank asset), any future asset loaded through this same path with a
  primitive that *does* carry a `baseColorTexture` but is missing `TEXCOORD_0` will now silently get
  UV `(0,0)` baked onto every vertex and render wrong (texture sampled at one corner for the whole
  mesh) instead of failing — a fail-open behavior change whose only safety argument is "the current
  caller happens not to trigger it," not an invariant the loader enforces. This is CWE-20 (Improper
  Input Validation) / OWASP ASVS 5.1: a validation relaxation at a public parsing boundary must not
  depend on assumptions about caller behavior outside that boundary. It is also exactly the STRIDE
  "malformed-input handling gap in `load_gltf`'s broader parsing path" category the review brief
  calls out.
  **What must change**: gate the default so it only applies when the primitive resolves to no
  texture — e.g. read/resolve `texture` first (or at least check
  `primitive.material().pbr_metallic_roughness().base_color_texture().is_some()`) and keep the
  existing hard error (`"primitive is missing TEXCOORD_0"`) when a texture *is* present but
  `TEXCOORD_0` is absent; only default to `[0.0, 0.0]` in the texture-less case. Additionally,
  `tests::primitive_missing_texcoord_is_rejected` (src/model.rs:807-834, currently asserting the
  hard-error case unconditionally) must be updated to cover both branches post-fix: (a) missing
  `TEXCOORD_0` + no texture → succeeds with defaulted UVs, and (b) missing `TEXCOORD_0` + a
  `baseColorTexture` present → still a clean `Err`, so the texture-present gap this objection raises
  is pinned by a regression test rather than left to the honor system.

## Objections (round 2, multi-primitive amendment)

- `specs/023-scene-graph-ownership.md:127-131` (the multi-primitive `load_mesh` redesign) and its
  mirrored `## Public API` bullet: the new design is specified only as "iterates every primitive of
  the mesh, building one `LoadedMesh` per primitive" — it says nothing about what happens when that
  iteration yields zero primitives. The current code (`src/model.rs:102-111`) treats an
  empty-primitives mesh as a hard `Err("mesh has no primitives")` *before* even reaching the
  single-vs-multiple check; the spec's described replacement (a plain iterate-and-build-`Vec` loop
  with no stated zero-case guard) would, as literally written, silently produce zero `LoadedMesh`
  entries for such a mesh and let `load_gltf` return `Ok` — turning a loud parse-time failure into a
  silent no-op. This is the same category of fail-open-at-a-parsing-boundary problem (CWE-20 / ASVS
  5.1) that round 1's objection raised and corrected for on the `TEXCOORD_0` path —
  `load_gltf`/`load_mesh` are general-purpose public functions over arbitrary/untrusted glTF, not
  scoped to the tank asset, so a malformed or adversarial mesh entry with an empty `primitives` array
  must not be allowed to silently vanish instead of failing loudly.
  **What must change**: the Interactions bullet must explicitly state that `load_mesh`'s existing
  "mesh has no primitives" hard error is preserved (checked before or independent of the
  per-primitive iteration) under the new `Result<Vec<LoadedMesh>>` shape, and the `## Test plan` must
  add an explicit regression test for this boundary — a mesh with an empty `primitives` array still
  yields `Err("mesh has no primitives")` after the refactor.

## Outcome

Implemented as specified, after three implementation-time corrections (two caught by the design-time
security gate, one a pure geometry bug found and fixed during implementation) — each documented
in-place above rather than left as a gap between spec and code.

**The decision stands as designed**: `examples/tank.rs` proves hierarchical transform composition is
the caller's job. It builds a 9-`Object` flat `Vec<Object>` each frame (5 chassis + 3 turret + 1 gun)
from three pivot matrices (`chassis_pivot`/`turret_pivot`/`gun_pivot`) composed in plain example code,
and passes it to the existing, unmodified `render_objects_with_text`. No `SceneNode`/`SceneGraph`
type, no library-level camera type, and no public API change exist anywhere in `src/`.

**Two `src/model.rs` amendments landed, both internal and both security-reviewed**:
1. `load_mesh` now defaults a missing `TEXCOORD_0` to `[0.0, 0.0]` *only* when the primitive's
   material resolves no `base_color_texture`; a textured primitive missing `TEXCOORD_0` still
   hard-errors exactly as before (round-1 security objection: an unconditional default would have been
   a fail-open gap for a future textured-but-UV-less asset).
2. `load_mesh`'s signature changed to `Result<Vec<LoadedMesh>>`, with the actual per-primitive work
   extracted into a new private `load_primitive`; `visit_node` extends `meshes` instead of pushing one
   entry per node. The pre-existing zero-primitives guard was explicitly preserved, checked before any
   per-primitive iteration (round-2 security objection: the first draft of this amendment didn't say
   so, risking a silent empty-`Vec` instead of the original `Err("mesh has no primitives")`).
   `LoadedMesh`'s public field shape and `load_gltf`'s signature are unchanged in both amendments —
   confirmed by three passing design-time security-gate rounds.

**A third correction, geometry-only, no security relevance**: the asset's baked `world_transform`s
are not pure translations (an earlier draft of this spec claimed they were) — every selected mesh
carries an identical ×100 scale composed with a −90° rotation about X, an FBX→glTF import artifact.
Extracted once as `PART_LOCAL_CORRECTION` and applied as the innermost factor on every leaf
`Object.model` (translation-derived pivot offsets were unaffected, since translation is independent
of that 3×3 block). A follow-on consequence of the same −90°-about-X fact: pitching the barrel about
local X (the spec's original formula) would have been an invisible roll, since rotation about X fixes
vectors already pointing along X — the barrel's long axis, post-correction, still points along local
X. Changed to pitch about local Z instead, the axis that actually tilts the barrel's forward direction
relative to world up.

**Mesh ranges, confirmed against the real loader output** (not assumed from raw glTF numbers, per
this spec's own Open Questions): `loaded.meshes.len() == 11` in traversal order — `GUN_MESH_RANGE =
0..1`, `CHASSIS_MESH_RANGE = 1..6` (5 primitives), indices `6..8` are the ignored `TrackMesh.R`/`.L`
siblings (never read), `TURRET_MESH_RANGE = 8..11` (3 primitives).

**Test coverage**: `src/model.rs` gained five tests across the two amendments —
`primitive_missing_texcoord_without_texture_defaults_uv_to_zero`,
`primitive_missing_texcoord_with_texture_is_still_rejected`,
`multi_primitive_mesh_yields_one_loaded_mesh_per_primitive`,
`single_primitive_mesh_still_produces_exactly_one_loaded_mesh`, and
`empty_primitives_array_is_still_rejected` — all passing, alongside the full pre-existing suite (177
passed / 35 ignored GPU-only / 0 failed, 4 doc-tests), including the pre-existing
`mecha_ziu_glb_loads_all_twenty_meshes_and_one_shared_texture` regression confirming neither amendment
changed behavior for an asset that already had `TEXCOORD_0` and single-primitive meshes throughout.
`cargo fmt --all -- --check`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo build
--all-targets`, and `cargo build --examples` all pass clean, independently re-verified after the
pitch-axis correction.

**Fourth correction, found by the human playtester, not this harness**: the first playtest reported
the turret and barrel working but the chassis appearing not to move at all, with the camera framed
wrong ("should be behind the tank looking down the Z axis"). Root cause: the chase camera's offset
was rotated by `chassis_pivot`, making it rigidly co-rotate with `chassis_heading` — see the corrected
"Chase camera" entry above for why that makes chassis translation/rotation provably invisible on
screen regardless of whether the underlying `chassis_pos`/`chassis_heading` state is updating
correctly (it was). Fixed by following only `chassis_pos`, not `chassis_pivot`; `cargo fmt`/`clippy`/
`build --examples` re-verified clean after the change. This is the kind of bug the agent-only gate
suite (fmt/clippy/build/test) structurally cannot catch — nothing about it is a compile error, a
clippy lint, or a test failure, since the math was internally consistent, just visually wrong — which
is exactly why this spec's Test plan marks the interactive check `[human]` rather than relying on the
automated gates alone.

**Fifth and sixth corrections, from the second playtest**: the camera fix confirmed working (the
human playtester saw the chassis translating correctly once it was pointed out there was simply
nothing in the scene to show it against) — but surfaced two more playtest-only findings, neither
catchable by the agent-only gate suite for the same reason as the camera bug: both are about what the
scene *looks like*, not whether it compiles, lints, or passes a unit test.
1. **No fixed-world reference** — added a static checkerboard ground quad (`examples/cube.rs`'s
   existing checker-quad technique, scaled up) purely as a visual anchor; amended the Non-goals entry
   that previously ruled out "terrain" to carve out this one static, non-interactive visual quad
   while still ruling out physics/collision/gameplay terrain.
2. **Model-forward mismatch** — the human asked that the tank face the direction the camera points;
   investigation (not a guess) found the hull's visual nose faced the asset's authored local axis,
   not this example's `+Z`-forward convention. Derived the needed correction from `Tank_Gun`'s own
   asymmetric vertex bounds (confirms `-X` is the muzzle direction) and folded a `rotate(Y, 90°)`
   into `PART_LOCAL_CORRECTION`.

Re-verified `cargo fmt --all -- --check`, `cargo clippy --all-targets --all-features -- -D warnings`,
`cargo build --all-targets`, `cargo build --examples`, and `cargo test` clean after both changes.

**Seventh and eighth corrections, from a third playtest screenshot**: the model-forward alignment
above was incomplete, and its own side effect broke something already-fixed:
1. **Offset/geometry desync** — folding the alignment into `PART_LOCAL_CORRECTION` rotated each
   part's geometry but not `turret_offset`/`gun_offset_from_turret`, the vectors placing a child
   relative to its parent. The screenshot showed exactly the predicted symptom: turret shifted toward
   one corner of the hull, barrel crossing diagonally over the top instead of pointing forward off
   it. Fixed by rotating both offsets through the same alignment via a new `rotate_direction` helper
   (see the corrected "Model-forward alignment" entry above for the matrix-identity argument for why
   this keeps the pivot formulas themselves unchanged).
2. **Pitch-axis re-degeneration** — the model-forward alignment's extra `rotate(Y, 90°)`, applied
   *inside* `PART_LOCAL_CORRECTION`, carries the barrel's long axis from local X onto local Z before
   `gun_pivot`'s own pitch rotation ever sees the vertices. The Z-axis pitch chosen in the prior round
   (correct before this alignment existed) became the new degenerate case — reported by the human as
   "the barrel rotates around its Z-axis, which is incorrect" — and the fix is to flip it back to
   **X**, which is perpendicular to the now-Z-aligned barrel and to world Y. See the corrected
   `gun_pivot` formula above for the full reasoning chain (this is the second time this specific axis
   has flipped, and both flips trace to the same underlying rule).

Re-verified `cargo fmt --all -- --check`, `cargo clippy --all-targets --all-features -- -D warnings`,
`cargo build --all-targets`, `cargo build --examples`, and `cargo test` clean after both fixes.

**Fourth playtest: passed.** The human confirmed the turret/gun sit correctly on the hull, the barrel
pitches rather than rolls, and the ground quad makes chassis motion legible — "looks good... for this
pass." One explicit, accepted characteristic rather than a defect: the chase camera follows
`chassis_pos` without rotating with `chassis_heading` (see the corrected "Chase camera" entry above),
so it does not swing around behind the tank as it turns the way a conventional third-person follow
camera would. The human noted this and confirmed it's fine as-is; left unchanged.

This spec's acceptance criteria are now satisfied. Every geometry correction in this spec's history
(seven total, across five playtest rounds) came from a human screenshot or playtest report, never
from the automated gate suite (`fmt`/`clippy`/`build`/`test`), which structurally cannot judge "does
this look right" — consistent with the Test plan's own `[human]` tag on exactly this criterion.
