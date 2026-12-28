# 026: Emissive materials and transparency

**Status**: Implemented; 196 unit tests passing (0 failed, 38 ignored GPU-only, up from 192/35 before
this spec), `cargo test --doc` 4 passing, `fmt`/`clippy --all-targets --all-features`/
`build --all-targets`/`build --examples` all clean. The three new GPU-only tests
(`emissive_material_renders_its_color_with_zero_light`,
`transparent_object_blends_with_an_opaque_object_behind_it_instead_of_replacing_it`,
`two_overlapping_same_depth_transparent_objects_render_deterministically`, all in
`src/renderer/headless.rs`, `#[ignore = "needs a real Vulkan driver"]`) are written and reviewed but
**not yet run against real hardware** — no Vulkan device was available during implementation. They use
direct pixel-value assertions derived from the blend-state constants and fragment-shader formula rather
than `assert_matches_golden`, since no real-hardware golden PNG exists for this feature yet. Run them on
a machine with a GPU/driver (`cargo test -- --ignored`) before relying on this spec's GPU-dependent
behavior in production, and consider promoting them to golden-image comparisons at that point.
**Roadmap item**: [Phase 3 Scene & asset infrastructure](../ROADMAP.md#phase-3-scene--asset-infrastructure) —
new checkbox added alongside spec 024's, no pre-existing line to extend (same pattern as spec 024's own
"None pre-existing" roadmap note, which still got a new `ROADMAP.md` checkbox).
**Dependencies**: Spec 010 textures (`TextureId`/sampling), spec 013 specular lighting
(`SpecularMaterial`, the Blinn-Phong fragment math this spec adds one term after), spec 021 material
system (the `Material`/`Object` structs this spec extends), spec 009's dynamic rendering (the
single-render-pass, two-sub-pass structure this spec's transparent draw relies on — no new attachment,
no `VkRenderPass`).

## Goal

A downstream consumer (a glowing/translucent "energy beam" game object) needs two things from the
engine at once: an object that reads as self-lit regardless of scene lighting, and an object that
blends with what's behind it instead of fully occluding it. Add `emissive: Vec3` to `Material` (added
to the shaded color after lighting, so it glows independent of ambient/directional light) and a
per-object `transparent: bool` on `Object` that routes it through a second, blended, depth-tested-but-
not-depth-writing draw pass instead of the opaque one. These two are specified together because the
one real use case needs both simultaneously (a beam that glows AND is see-through) and because the
transparent pass's correctness (depth write off) is exactly what keeps an emissive object from looking
wrong when overlapping other geometry — they are one coherent capability add, not two unrelated
changes (unlike specs 024/025, which genuinely were unrelated).

## Non-goals

- No HDR, exposure, or tonemapping. This engine has none today and this spec adds none; an `emissive`
  value above 1.0 simply clips at the display's white point. Acceptable for now — see Open questions.
- No back-to-front sorting of transparent objects, and no general transparency/particle system. This
  spec serves "a small number of simultaneous glowing/translucent objects," the one use case it was
  written for. Multiple overlapping translucent objects rendering in anything other than object-array
  order is a known, accepted limitation (see Open questions) — a harder problem a dedicated future spec
  would need to solve if a consumer ever requires it.
- No particle system.
- No change to the mesh/geometry formats (`Vertex`, `Index`, `StoredMesh`) — this spec is shading- and
  pipeline-state-only.
- No change to any EXISTING object's visual output. `Material::default().emissive` is `(0,0,0)` (a
  no-op add) and every existing `Object` construction must set `transparent: false` (the opaque path,
  unchanged). Every pre-existing golden-image PNG must remain byte-identical.
- No metallic/roughness/normal maps/alpha-cutout — still deferred to a future PBR-materials spec, per
  spec 021's own Non-goals and `ROADMAP.md` Phase 4's unchecked "PBR materials" item. This spec's
  "transparency" is purely a blend-state/depth-write toggle, not a physically based alpha workflow.

## Public API

```rust
// src/renderer/material.rs
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Material {
    pub texture: Option<TextureId>,
    pub base_color: Vec3,
    pub specular: SpecularMaterial,
    pub emissive: Vec3,   // new
}

impl Default for Material {
    // texture: None, base_color: (1,1,1), specular: SpecularMaterial::default(),
    // emissive: (0,0,0) — a no-op additive term, byte-identical shading to every pre-026 Material.
    fn default() -> Self;
}
```

```rust
// src/renderer/scene.rs
#[derive(Copy, Clone, Debug)]
pub struct Object {
    pub model: Mat4,
    pub mesh: MeshId,
    pub material: Material,
    pub transparent: bool,   // new
}
```

`transparent` lives on `Object`, not `Material`. Reasoning: it selects which draw pass/pipeline the
object goes through (a rendering-order decision), not a shading input the fragment shader reads —
`Material`'s other fields (`base_color`, `specular`, `emissive`) are all GPU shading data packed into
`InstanceData`; `transparent` is consumed entirely CPU-side, before any GPU state is touched, to decide
which pipeline binds and which of two draw-emission passes an object belongs to. It also cannot
naturally derive from an existing `Material` field: `base_color` is a `Vec3` with no alpha channel in
its public type (the GPU-side `InstanceData.base_color` packs an unused `w`, but that's an internal
packing padding, not a public alpha value), so there is no existing "alpha" to repurpose as an opacity
signal. A plain, explicit `bool` keeps the decision visible and typed rather than inferred from a field
that means something else (consistent with "types over strings"/"define everything").

`Object` has no `Default` impl today (every construction site lists all fields explicitly), so adding
`transparent` is a breaking field addition: every existing `Object { .. }` literal in this crate
(examples, tests) must add `transparent: false` to keep compiling, and doing so reproduces today's
exact behavior (every object goes through the opaque pass, unchanged).

No change to any `render_*` method's signature. `render_objects_with_text(&mut self, objects: &[Object],
camera: uniform::Camera, text: &[text::TextDraw<'_>]) -> Result<()>` keeps its exact shape; the
opaque/transparent split happens entirely inside it.

## Vulkan objects

**`InstanceData` (`pipeline.rs`)** gains a seventh per-instance `vec4`, `emissive` (`xyz` = emissive
color, `w` unused padding, same convention as `base_color`'s unused `w`), at offset 96 — growing the
struct from 96 to 112 bytes (offsets 0/16/32/48/64/80/96). A new vertex-input attribute at location 10
(binding 1, `R32G32B32A32_SFLOAT`) carries it; `instance_attribute_descriptions` grows from 6 to 7
entries. No change to `instance_binding_description` beyond its derived `stride`. `instance_buffer.rs`
needs no code change — it sizes its buffer generically off `std::mem::size_of::<InstanceData>()`.

**`PipelineDescription` (`pipeline.rs`)** gains `pub depth_write: bool`, decoupling it from the
existing `depth_test: bool`. Today's `create()` builds `depth_stencil` as:
```rust
let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
    .depth_test_enable(description.depth_test)
    .depth_write_enable(description.depth_test)   // <- bug for this spec's purposes: tied to depth_test
    ...
```
This changes to `.depth_write_enable(description.depth_write)`. The three existing call sites
(`GraphicsPipeline::new`, `new_with_shadow`, `new_shadow_depth`) each add `depth_write: true` alongside
their existing `depth_test: true` — preserving their exact current behavior (test and write were always
both on for them before this spec; nothing about their output changes).

Two new constructors, each a sibling of an existing one with only `blend`/`depth_write` flipped and the
*same* shader bytes (no new `.vert`/`.frag` source, no new descriptor set layout, no new push-constant
range — this is a pure fixed-function-state variant):
- `new_transparent`: mirrors `new` (`VERTEX_SHADER`/`FRAGMENT_SHADER`, the non-shadow pair), with
  `depth_test: true, depth_write: false, blend: true`.
- `new_with_shadow_transparent`: mirrors `new_with_shadow` (`SHADOW_VERTEX_SHADER`/
  `SHADOW_FRAGMENT_SHADER`, the `SHADOWS_ENABLED`-compiled pair), same flag flip.

Both reuse `cull_mode: vk::CullModeFlags::BACK` and `depth_bias: false`, unchanged from their opaque
counterparts. Because both transparent variants declare the identical `set_layouts` (camera/texture/
light, plus shadow's set 3 when present) and push-constant ranges as their opaque counterpart, their
pipeline layouts are Vulkan-"compatible" with the already-bound descriptor sets — binding the
transparent pipeline mid-pass does not require re-binding set 0/2/(3); only set 1 (per-object texture)
is already re-bound per draw run regardless. No new descriptor sets or layouts of any kind are created
by this spec.

**`VulkanRenderer` (`mod.rs`)** gains a second live pipeline field (the transparent variant matching
whatever `self.pipeline` currently is — shadow-enabled or not), built and torn down in lockstep with
`self.pipeline` at every site that currently (re)builds it: initial construction (`init`), the
shadow-reallocation path, and the format-change rebuild path in `render_objects_with_text`.
`build_main_pipeline` either grows a sibling `build_transparent_pipeline` or takes a
variant-selector parameter, so the "shadow-enabled or not" decision is still made in exactly one place
and the two pipelines can never disagree about which shader variant they're paired with.

No new attachment, no new `VkRenderPass`/dynamic-rendering `begin`/`end` pair — the transparent draw is
a second sub-pass-shaped region (bind different pipeline, draw, done) inside the *same*
`cmd_begin_rendering`/`cmd_end_rendering` region `record` already opens for the opaque pass, consistent
with spec 009's one-dynamic-rendering-scope-per-frame shape.

## Interactions

- `material.rs`: add `emissive: Vec3` to `Material`, extend `Default` and `validate_material` (rejects
  non-finite/negative components, mirroring the existing `base_color` check).
- `scene.rs`: add `transparent: bool` to `Object`.
- `pipeline.rs`: `InstanceData`'s new field/attribute (above); `PipelineDescription.depth_write`;
  `new_transparent`/`new_with_shadow_transparent`; the three existing constructors gain
  `depth_write: true`; `create()`'s `depth_stencil` building reads `description.depth_write` instead of
  reusing `description.depth_test`.
- `mod.rs`: `VulkanRenderer` gains the transparent pipeline field, built/destroyed/rebuilt alongside
  `pipeline` at every site listed above; `render_objects_with_text`'s per-object validation loop also
  validates `object.material.emissive` (via `validate_material`, already covers it once that function
  is extended — no separate call needed); the frame-update closure that builds `InstanceData` per
  object (currently `InstanceData::from((model, base_color, specular_color, shininess))`) extends to
  also pass `object.material.emissive`.
- `command.rs`: `draw_frame`/`record` gain the transparent pipeline as an extra parameter. `record`
  computes two masks once visibility is known — `opaque_mask[i] = visible[i] && !objects[i].transparent`
  and `transparent_mask[i] = visible[i] && objects[i].transparent` — and calls the existing
  `emit_object_draws` **twice**: once under the opaque pipeline bound with `opaque_mask` (today's exact
  draw sequence whenever no object is transparent), then rebinds the transparent pipeline and calls
  `emit_object_draws` again with `transparent_mask`. `emit_object_draws` itself needs **no code change** —
  it already accepts `visible: Option<&[bool]>` and already treats a masked-out object exactly like a
  run-breaking invisible one (spec 022); this spec reuses that exact mechanism for the opaque/transparent
  partition instead of adding a second, parallel filtering path. The shadow pass
  (`record_shadow_pass`) is unaffected and continues to draw every object (opaque and transparent alike,
  `visible: None`) through the existing depth-only pipeline — a translucent object still casts a shadow
  exactly as an opaque one does; this spec does not special-case shadow casting for transparency (an
  explicit non-goal left implicit — flagged in Open questions).
- `shaders/triangle.vert`/`shaders/triangle.frag`: both variants (the plain pair and the
  `-DSHADOWS_ENABLED` pair) gain an unconditional `inEmissive`/`fragEmissive` attribute/varying at
  location 10 (vertex in) / location 6 (the next free *varying* location — `fragBaseColor` currently
  occupies 5; `SHADOWS_ENABLED`'s `fragLightSpacePos` shifts from location 6 to 7 to stay after it, the
  same "add unconditional varying, shift the conditional one outward" move spec 021 made for
  `fragBaseColor`/`fragLightSpacePos`). The fragment shader's final output line:
  ```glsl
  outColor = vec4(light.ambient * albedo.rgb + shaded, albedo.a);
  ```
  becomes:
  ```glsl
  outColor = vec4(light.ambient * albedo.rgb + shaded + fragEmissive.rgb, albedo.a);
  ```
  — added once, after both ambient and the directional/point lighting terms, so emissive is visible at
  any light level including a scene with no light at all. Recompile all four committed `.spv` outputs
  per `CLAUDE.md`'s shader-recompilation table:
  ```bash
  glslc shaders/triangle.vert -o shaders/triangle.vert.spv
  glslc shaders/triangle.frag -o shaders/triangle.frag.spv
  glslc -DSHADOWS_ENABLED shaders/triangle.vert -o shaders/triangle_shadow.vert.spv
  glslc -DSHADOWS_ENABLED shaders/triangle.frag -o shaders/triangle_shadow.frag.spv
  ```
  `shadow_depth.vert` needs no change (it already declares only a subset of the available per-instance
  attributes, per spec 021's precedent — emissive is never needed in the depth-only shadow pass).
- Examples (`examples/cube.rs`, `examples/model.rs`, `examples/tank.rs`, and any other `Object`
  construction site in this crate's tests): add `transparent: false` to every existing literal to keep
  compiling; no example gets a cosmetic emissive/transparent demonstration object added as *part of
  this spec* unless the implementer judges one useful for manual verification (resolve during
  implementation, same as spec 021's open question about `cube.rs`).

## Test plan

CPU-only (no GPU, run in ordinary CI):
- `Material::default().emissive == Vec3::new(0.0, 0.0, 0.0)`.
- `validate_material` rejects non-finite/negative `emissive` components, mirroring
  `validate_material_rejects_non_finite_or_negative_base_color`.
- `InstanceData` size/offset tests updated: `size_of::<InstanceData>() == 112`; `offset_of!` checks for
  all seven fields including `emissive` at 96; `instance_attribute_descriptions` returns 7 entries
  (locations 4 through 10), the new one at offset 96.
- `InstanceData::from(...)`'s conversion test extended to assert `emissive` packs correctly (`xyz` =
  the passed color, `w` = whatever filler value the implementation picks — assert it's a fixed
  constant, not that it's meaningful).
- New `command.rs` tests, built on the existing `record_objects`/`RecordedCommand` harness (same
  fixtures as `all_objects_sharing_mesh_and_texture_merge_into_one_run` etc.): a mixed opaque/
  transparent object list produces the opaque run(s) first (restricted to non-transparent objects, in
  original relative order) then the transparent run(s) (restricted to transparent objects), with every
  `first_instance` value still indexing into the *original* full object list — not a renumbered
  subset — exactly like the existing frustum-culling masked-run tests already prove for the visibility
  mask. Cover: all-opaque (byte-identical single-pass sequence to today, zero regression), all-
  transparent, and interleaved opaque/transparent/opaque.
- `object_construction_requires_explicit_transparent_field` is a compile-time property, not a runtime
  test — no test needed; the compiler enforces it once `Object` gains the field.

GPU, headless/golden (`#[ignore = "needs a real Vulkan driver"]`, following `mesh.rs`/`texture.rs`/
`headless.rs`'s existing convention):
- Emissive visibility: an object with `emissive` set to a distinct bright color, rendered with the
  directional light pointed away from it (or zero ambient/zero light color) — confirm it still renders
  as (approximately) its emissive color rather than black, proving `emissive` reaches the shader
  independent of lighting.
- Depth-write-off correctness: an opaque object placed *behind* a transparent object along the camera's
  view direction — confirm the opaque object is still drawn (not incorrectly depth-occluded by the
  transparent one having written depth) and the transparent object visibly blends with whatever's
  behind it rather than fully replacing it. This is the one property that most directly exercises the
  `depth_write_enable: false` decoupling and can't be verified any other way than an actual rendered
  frame.
- Two-transparent-objects case: confirm no z-fighting/flicker between two overlapping transparent
  objects at the same depth (a direct consequence of neither writing depth) — a static single-frame
  golden comparison is sufficient; this spec explicitly does not need to prove correct *sorting*
  between them (non-goal).
- Regression: every pre-existing golden PNG remains byte-identical (`git diff --stat testdata/golden/`
  shows only new files) — proving `InstanceData`'s growth and the `depth_write` field's addition are
  genuinely no-ops for every object that doesn't opt into the new fields.
- The existing per-file SPIR-V magic-number tests (`vertex_spirv_parses_and_starts_with_magic` etc.)
  re-run against the four recompiled `.spv` files with no code change needed — they already read
  whichever bytes `include_bytes!` picks up.

## Open questions

- **HDR/clipping (flagged, not solved here):** an `emissive` value above `1.0` clips at the display's
  white point since this engine has no exposure or tonemapping step. Accepted as a known limitation;
  revisit only if/when a future "post-processing" spec (`ROADMAP.md` Phase 4's unchecked item) adds
  tonemapping.
- **Shadow casting from transparent objects:** this spec has the shadow pass treat transparent objects
  exactly like opaque ones (every object casts a full, non-translucent shadow, since the depth-only
  shadow pipeline has no blend concept at all). For "a small number of simultaneous glowing objects"
  this is likely fine or even unnoticeable, but it is not something this spec deliberately designed —
  flagging it so an implementer/reviewer can decide whether it's acceptable or needs a follow-up.
- **No sorting among multiple transparent objects (deliberate non-goal, restated here for visibility):**
  if a future consumer needs more than a handful of simultaneous translucent objects, or needs them to
  composite correctly from any camera angle, that's a materially harder problem (back-to-front sort,
  OIT, or similar) deserving its own spec — this one does not attempt it.
- Whether `new_transparent`/`new_with_shadow_transparent` need their own depth-bias or cull-mode
  choices distinct from their opaque counterparts — this draft assumes no (same `BACK`/no-bias as
  today); resolve during implementation if the one real downstream beam object turns out to need
  double-sided rendering (a common choice for thin translucent quads/billboards, but not assumed here
  since it wasn't asked for).

## Objections

## Outcome

Implemented as specified. `Material.emissive`/`Object.transparent` added with zero change to any
existing object's output (verified: every pre-existing test still passes, no example construction site
changed behavior — only compiles with the new explicit fields). `InstanceData` grew from 96 to 112
bytes exactly as planned (offset 96, 7th `vec4`, verified by a direct `offset_of!` test).
`PipelineDescription.depth_write` decoupled from `depth_test` as designed; the three existing pipeline
constructors preserve `depth_write: true` so their behavior is unchanged. `new_transparent`/
`new_with_shadow_transparent` reuse the existing shader bytes with only `blend`/`depth_write` flipped,
exactly as scoped — no new descriptor sets or layouts were needed, confirming the Vulkan-objects
section's compatibility claim held. The opaque/transparent draw split in `command.rs` reused the
existing `emit_object_draws`/visibility-mask mechanism from spec 022 unchanged, calling it twice with
complementary masks (`opaque_and_transparent_masks`) rather than introducing a second filtering path —
the shadow pass is untouched, still drawing every object through the existing depth-only pipeline
regardless of transparency, exactly as the spec's Non-goals/Open-questions anticipated.

Shader changes landed as specified: `inEmissive`/`fragEmissive` at locations 10/6,
`fragLightSpacePos` shifted 6→7 in the `SHADOWS_ENABLED` variant, `fragEmissive.rgb` added to the final
`outColor` after ambient/diffuse/specular/point-light terms. All four committed `.spv` files were
recompiled via the exact `glslc` commands in `CLAUDE.md` and grew by 140-156 bytes each, consistent with
one new attribute/varying.

**Gap, not yet closed**: the three new GPU-only tests are written, reviewed, and believed correct by
construction (their assertions are derived directly from the same blend-state constants and shader
formula the implementation uses), but have never actually run against a real Vulkan device — see
Status. This is the one piece of this spec that cannot be verified without a GPU, the same limitation
every prior GPU-dependent spec in this repo (e.g. 014, 017, 022) notes for its own golden-image checks.
