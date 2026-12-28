# 025: Texture dimension guard

**Status**: Implemented; unit tests passing.
**Roadmap item**: None — a hardening fix found incidentally while auditing a downstream consumer's code,
not a tracked feature. No `ROADMAP.md` checkbox corresponds to this.
**Dependencies**: Spec 010 (textures), spec 014 (mipmaps/`TextureOptions`) — this guard sits inside
`StoredTexture::new`, the single constructor both `VulkanRenderer::create_texture_with_options` and
`HeadlessRenderer::create_texture_with_options` already funnel through.

## Goal

While auditing a downstream consumer (`mecha-ziu-rs`, the Mecha-Ziu port) for code worth hoisting into this
engine (see spec 024), found that consumer's own texture-upload path carried a width/height ceiling —
`MAX_IMAGE_DIMENSION = 8192`, checked against a PNG's decoded header before allocating its pixel buffer —
that **this engine has never had anywhere in its own texture path**. `create_texture`/
`create_texture_with_options` (`src/renderer/mod.rs`) accept already-decoded `rgba8: &[u8]` plus `width`/
`height: u32` with no ceiling at all before `StoredTexture::new` proceeds to mip-policy selection and GPU
image creation. This engine's own examples (`examples/model.rs`, `examples/tank.rs`) decode PNG inline and
call `create_texture` with the decoded dimensions, also with no guard — so every consumer of this engine
today, including its own examples, is exposed to the same gap the downstream consumer had already found
worth closing in its own code. This spec closes it once, centrally, for every caller.

This is not a report of a crash or an exploited asset — no specific malicious or oversized texture
triggered this. It is a proactive hardening found by comparing a consumer's defensive code against the
engine's own, equivalent code path having none.

## Non-goals

- Not revisiting `model::load_gltf`'s undecoded-bytes design (spec 020) — textures still arrive at
  `create_texture` as already-decoded RGBA8; this guard validates the `width`/`height` arguments already
  passed in, adding no new decoding, no new dependency, and no change to what `load_gltf` returns.
- Not a configurable or runtime-tunable limit — a single `pub const MAX_TEXTURE_DIMENSION: u32`, not a
  per-call parameter or `TextureOptions` field. A consumer needing a different ceiling can fork or wrap
  `create_texture` itself; this spec doesn't design that extensibility preemptively.
- Not retrofitting `examples/model.rs`/`examples/tank.rs` to validate *before* decoding (i.e. checking a raw
  PNG header pre-allocation, the way the downstream consumer's own PNG-decode step does). This spec's guard
  runs *after* decode, on the `width`/`height` the caller already computed — it cannot prevent a caller's
  own pre-decode allocation if the caller's decoder itself allocates a huge buffer before calling
  `create_texture`. See Open questions.
- Not deriving the limit from the selected device's actual capabilities (e.g.
  `VkPhysicalDeviceLimits::maxImageDimension2D`) — a fixed constant, chosen to match the downstream
  consumer's own value for consistency, not derived from this engine's own device-capability queries. See
  Open questions.

## Public API

One new public constant, no signature change to any existing function:

```rust
// src/renderer/texture.rs
pub const MAX_TEXTURE_DIMENSION: u32 = 8192;
```

`create_texture`/`create_texture_with_options` (on both `VulkanRenderer` and `HeadlessRenderer`) keep their
existing signatures and `Result<TextureId>` return type — callers now additionally observe an `Err` when
`width` or `height` exceeds `MAX_TEXTURE_DIMENSION`, documented as a new case in the guard's own doc
comment (not restated on every public call site, following this file's existing convention of documenting
validation at the point it happens — see `validate_specular`'s equivalent placement).

## Vulkan objects

None new. The check runs as the first line of `StoredTexture::new`, before `select_mip_policy_for` or any
`Vk*` object creation — on rejection, nothing has been allocated yet, so no rollback/teardown path is
introduced (unlike `SampledImage::new_rgba8_srgb`'s own validation failures a few lines later, which do
need the existing descriptor-pool/image rollback since GPU resources may already exist by that point).

## Interactions

`src/renderer/texture.rs` only: a new private `validate_texture_dimensions(width, height) -> Result<()>`
function, called once at the top of `StoredTexture::new`. `src/renderer/mod.rs` and
`src/renderer/headless.rs` are unchanged — both already funnel through `StoredTexture::new`, so the guard
covers both the real and headless renderer paths from a single insertion point.

`validate_texture_dimensions` is deliberately pulled out as its own pure, non-Vulkan-calling function so it
is unit-testable without a real or headless device — this repo's CI runner has no GPU (see `CLAUDE.md`'s
Quality gates), so any test exercising `StoredTexture::new` directly needs `#[ignore = "needs a real Vulkan
driver"]`, same as the existing `stored_texture_new_rolls_back_cleanly_on_a_validation_error` test; testing
the pure guard function separately avoids that restriction for this spec's own coverage.

Returns `VulkanError::ValidationError`, matching this file's existing style for caller-input-validation
failures (`validate_specular`'s established pattern), not a new error variant.

## Test plan

Three unit tests, mirroring the downstream consumer's own equivalent test names/shapes
(`decode_and_validate_texture_png_{accepts_an_in_limit,rejects_a_texture_past_the_dimension_limit,accepts_a_texture_exactly_at_the_dimension_limit}`),
adapted to this guard's narrower scope (dimensions only, no PNG decode involved):

- `validate_texture_dimensions_accepts_an_in_limit_texture`
- `validate_texture_dimensions_rejects_a_texture_past_the_dimension_limit` (asserts the specific
  `VulkanError::ValidationError` variant, not just `is_err()`)
- `validate_texture_dimensions_accepts_a_texture_exactly_at_the_dimension_limit` (boundary: exactly
  `MAX_TEXTURE_DIMENSION` is accepted; only values *exceeding* it are rejected)

Also verified: `cargo build --examples` passes unchanged — every existing example's textures are well under
8192px, so none newly fail.

## Open questions

- **Pre-decode protection remains the caller's job.** This guard only runs after a caller has already
  decoded an image and computed its `width`/`height` — it cannot stop a caller's own decoder from
  allocating an enormous buffer *before* ever calling `create_texture`, the way the downstream consumer's
  own `decode_and_validate_texture_png` does (checking the PNG header's declared dimensions before calling
  `reader.next_frame()`, which is what actually allocates the pixel buffer). This engine deliberately has no
  image-decoding dependency at all (spec 020's explicit "no `image`/`png`/`jpeg` crate in the real
  dependency graph" decision), so it structurally cannot offer an equivalent pre-decode guard itself — doing
  so would mean adding a real (non-dev) dependency on an image-codec crate, reversing that decision. The
  downstream consumer's own `src/model_load.rs` (`load_model_parts`/`decode_and_validate_texture_png`/
  `ModelPart`) was evaluated for a move into this engine alongside spec 024's animation sampler and
  deliberately *not* proposed, for exactly this reason — captured here as an open question for a future spec
  to resolve, not decided in this one. If this engine's scope ever changes to accept an image-codec
  dependency, re-visit whether `decode_and_validate_texture_png`-equivalent logic belongs here too; until
  then, every consumer remains responsible for guarding its own pre-decode allocation, and this guard is
  only the second, post-decode layer of defense.
- Whether `8192` is the right default for this engine's *other* consumers (e.g. the vulkan-tutorial
  project) — chosen here to match the downstream consumer's own already-reviewed constant for consistency,
  not derived from this engine's own device-capability queries (`VkPhysicalDeviceLimits::maxImageDimension2D`
  would be the more principled source, varying per physical device). A future spec could replace the fixed
  constant with a query against the selected device's actual limit.

## Outcome

Implemented exactly as specified, first try, no security-review bounces. `MAX_TEXTURE_DIMENSION` and
`validate_texture_dimensions` added to `src/renderer/texture.rs`; the guard call added as the first line of
`StoredTexture::new`. Three new tests added, all passing. Full gate suite (`fmt`/`clippy`/
`build --all-targets`/`build --examples`/`test --all-targets`/`test --doc`) passed clean alongside spec
024's changes — see that spec's Outcome for the combined test count. No existing example or test was
affected; every pre-existing texture upload in this repo's own test/example suite is well under the new
limit.
