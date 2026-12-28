# 024: Generic keyframe animation

**Status**: Implemented; unit tests passing (no GPU/Vulkan involvement — pure CPU logic).
**Roadmap item**: None pre-existing — `ROADMAP.md`'s Phase 3 "Model loading" bullet explicitly scoped
animation out ("no scene graph, no material system, no animation"), so this spec adds a new checkbox
rather than closing an already-tracked one.
**Dependencies**: `src/math.rs`'s `Mat4`/`Vec3`/`translate` (spec-less, part of Phase 0's math layer). No
other dependency — no Vulkan object, no renderer type, no `model.rs` involvement.

## Goal

A downstream consumer of this engine (the Mecha-Ziu port, `mecha-ziu-rs`) built a CPU-side keyframe
animation sampler against its own proprietary `.Model` asset format: a per-part rigid-transform timeline
(`AnimationClip`/`Keyframe`), a componentwise interpolator (`sample_pose`), a wrapped-time advancer
(`advance_playback_time`), a per-frame update step with a bind-pose fallback (`animate_object`), and a
render-matrix composer (`animated_model_matrix`). None of those five pieces reference the `.Model` format,
glTF, meshes specifically, or any other asset-pipeline concept — they operate purely on `f32`/`f64`
timelines and raw `[f32; 16]` transforms. This spec lifts that sampler into the engine as a generic,
format-agnostic module so any consumer with its own per-part rigid keyframe data (regardless of where it
comes from) can reuse it instead of re-deriving the same interpolation/wrap/fallback logic.

This is a port, not a new design: the four functions and their invariants are carried over faithfully from
the consumer's own already-working, already-tested implementation. The one deliberate change is field
naming (see Public API) — everything else is mechanical.

## Non-goals

- No quaternion/slerp rotation interpolation — componentwise lerp across all 16 matrix components, exactly
  matching the ported logic. A consumer needing physically-correct rotation interpolation must decompose
  and re-compose its own transforms before/after calling `sample_pose`.
- No skeleton/bone-hierarchy type, and no per-vertex skinning — this is per-part *rigid* transform
  animation only (one 4x4 per part per keyframe), the same scope the original consumer's asset format
  supports.
- No scene-graph type. Spec 023's decision stands unchanged: hierarchical transform composition remains the
  caller's responsibility. `animated_model_matrix`'s `model_placement: Mat4` parameter is a single flat
  factor the caller supplies, not a parent/child chain this module manages.
- No change to `model::load_gltf`'s texture-bytes-stay-undecoded design (spec 020), and no coupling between
  this module and `model.rs` at all — `animation.rs` has zero dependency on `model.rs` or any glTF type.
- No validation of `AnimationClip`'s own invariants (non-empty `keyframes`, finite and strictly-increasing
  `key_time`s, finite and strictly-positive `anim_duration`) inside this module. The struct's doc comment
  states the invariant; upholding it is the constructing caller's responsibility, exactly as it was in the
  original consumer (whose own `.Model` parser validated these before ever constructing one). This module's
  `sample_pose`/`advance_playback_time` math is only correct — never panics, never divides by zero — when
  the invariant holds; a caller that violates it gets incorrect numbers, not a defined error, the same
  contract the ported code already had.
- No multi-clip blending, cross-fading, named-animation lookup, or animation state machine — one clip, one
  continuous loop, exactly the ported scope.

## Public API

New module `src/animation.rs`, declared `pub mod animation;` in `src/lib.rs` — reachable only via
`m2s2_rust_vulkan::animation::...`, matching the existing `math`/`model` pattern (a cohesive sub-namespace a
consumer opts into), not root-re-exported like `Material`/`MeshId`/`Object` (which every consumer touches on
nearly every call).

```rust
pub struct Keyframe {
    pub key_time: f32,
    pub part_transforms: Vec<[f32; 16]>,
}

pub struct AnimationClip {
    pub anim_duration: f64,
    pub keyframes: Vec<Keyframe>,
}

pub fn sample_pose(clip: &AnimationClip, time: f32) -> Vec<[f32; 16]>;
pub fn advance_playback_time(playback_time: f64, dt: f32, anim_duration: f64) -> f64;
pub fn animate_object(
    clip: Option<&AnimationClip>,
    playback_time: &mut f64,
    dt: f32,
    bind_pose_transforms: &[[f32; 16]],
    object_label: &str,
) -> Vec<[f32; 16]>;
pub fn animated_model_matrix(
    position: Vec3,
    model_placement: Mat4,
    sampled_transform: &[f32; 16],
) -> Mat4;
```

**Deliberate naming deviation from the source port**: the consumer's original `Keyframe.mesh_transforms`
field is `part_transforms` here. "Mesh" is specific to the consumer's own `.Model`-format/glTF-mesh
vocabulary; this module makes no assumption about what's being animated (a mesh, a bone, a rigid body —
anything a consumer attaches a transform to), so "part" is the generic term. This is the only field/type
name that changed; every function name, signature shape, and behavior is unchanged from the port.

## Vulkan objects

None. Pure CPU logic — no `Vk*` object, descriptor, pipeline, or shader is created, read, or touched by this
module.

## Interactions

Only `crate::math` (`Mat4`, `Vec3`, `translate`). No interaction with `model.rs`, `renderer::*`, or any
other module — `animation.rs` is a leaf module with exactly one internal dependency.

## Test plan

Twelve unit tests, ported verbatim from the consumer's own test suite (field names updated for the
`part_transforms` rename), all pure/headless — no Vulkan, no GPU, run under plain `cargo test`:

- `sample_pose_returns_exact_keyframe_transforms_at_its_own_key_time`
- `sample_pose_interpolates_componentwise_at_the_midpoint`
- `sample_pose_clamps_before_the_first_and_after_the_last_keyframe`
- `sample_pose_on_a_single_keyframe_clip_is_constant_before_at_and_after`
- `sample_pose_at_a_keyframe_matching_the_bind_pose_equals_the_bind_pose`
- `advance_playback_time_wraps_modulo_anim_duration`
- `advancing_twice_by_dt_matches_advancing_once_by_two_dt` (frame-rate independence)
- `animate_object_falls_back_to_bind_pose_when_clip_is_none`
- `animate_object_falls_back_to_bind_pose_when_part_counts_mismatch`
- `animate_object_does_not_panic_when_bind_pose_is_empty_and_clip_mismatches`
- `animate_object_advances_and_samples_when_clip_matches`
- `animated_model_matrix_composes_translate_placement_and_mesh_transform`

`cargo test --all-targets`, `cargo fmt --all -- --check`, `cargo clippy --all-targets --all-features -- -D
warnings`, `cargo build --all-targets`, and `cargo build --examples` all verified clean after this change
(see Outcome).

## Open questions

None outstanding — the field-rename question (keep `mesh_transforms` for a byte-for-byte port, or rename to
a generic term) was raised with the consuming project's maintainer during planning and resolved in favor of
the rename, reflected in the Public API above.

## Outcome

Implemented exactly as specified, first try, no security-review bounces. `src/animation.rs` created with
all four functions and twelve tests; `pub mod animation;` added to `src/lib.rs`. Full gate suite
(`fmt`/`clippy`/`build --all-targets`/`build --examples`/`test --all-targets`/`test --doc`) passed clean:
192 unit tests passed (0 failed, 35 ignored GPU-only, up from 177 passed in spec 023's last recorded count —
the 12 new animation tests plus spec 025's 3 new texture-guard tests), 4 doc-tests passed. No change to any
other module's behavior — `animation.rs` is a pure addition with a single internal dependency on
`crate::math`.
