//! Generic CPU keyframe animation (spec 024): a named timeline of per-part rigid-transform
//! keyframes, sampled into an interpolated pose and composed into a render-ready model matrix.
//! No assumption about mesh format, skeleton, or asset pipeline -- callers own the asset loader
//! that fills in `AnimationClip`; this module only samples and composes.

use crate::math::{translate, Mat4, Vec3};

/// One timeline sample: the time (seconds) this keyframe is sampled exactly at, and one 4x4
/// rigid transform per animated part, in the caller's own stable part order.
pub struct Keyframe {
    pub key_time: f32,
    pub part_transforms: Vec<[f32; 16]>,
}

/// A named per-part rigid keyframe animation. `keyframes` must be non-empty with finite,
/// strictly-increasing `key_time`s, and `anim_duration` must be finite and strictly positive --
/// callers constructing this type are responsible for upholding both invariants (this module
/// never validates them; `sample_pose`'s bracketing-delta denominator and
/// `advance_playback_time`'s modulo wrap assume they hold).
pub struct AnimationClip {
    pub anim_duration: f64,
    pub keyframes: Vec<Keyframe>,
}

/// Returns `clip`'s per-part transforms at `time` (seconds), one transform per part in the
/// caller's own stable order, by componentwise-interpolating between the two keyframes whose
/// `key_time`s bracket `time`. Clamps to the first keyframe's transforms at or before its own
/// `key_time`, and to the last keyframe's transforms at or after its own `key_time` -- which
/// also covers a single-keyframe clip, since that one keyframe is simultaneously "first" and
/// "last".
///
/// Callers must uphold `AnimationClip`'s documented invariants (non-empty, finite,
/// strictly-increasing `key_time`s), so the bracketing-delta denominator below is always
/// strictly positive and `factor` is always finite and in `[0.0, 1.0]`.
pub fn sample_pose(clip: &AnimationClip, time: f32) -> Vec<[f32; 16]> {
    let keyframes = &clip.keyframes;
    let first = &keyframes[0];
    if time <= first.key_time {
        return first.part_transforms.clone();
    }
    let last = &keyframes[keyframes.len() - 1];
    if time >= last.key_time {
        return last.part_transforms.clone();
    }

    // `time` is strictly between the first and last `key_time`, and there are at least two
    // keyframes here (a single-keyframe clip would already have matched one of the clamps
    // above), so exactly one adjacent pair brackets it.
    let bracket = keyframes
        .windows(2)
        .find(|pair| time >= pair[0].key_time && time <= pair[1].key_time)
        .expect("time is bracketed by two adjacent keyframes (checked above)");
    let (a, b) = (&bracket[0], &bracket[1]);
    let factor = (time - a.key_time) / (b.key_time - a.key_time);

    a.part_transforms
        .iter()
        .zip(&b.part_transforms)
        .map(|(ta, tb)| {
            let mut out = [0.0f32; 16];
            for i in 0..16 {
                out[i] = ta[i] + (tb[i] - ta[i]) * factor;
            }
            out
        })
        .collect()
}

/// Advances `playback_time` by `dt` seconds and wraps the result modulo `anim_duration`. `dt`
/// should already be clamped by the caller (e.g. to some max-input-delta constant) before this
/// is called, so a stall can never jump playback far past one frame's worth of animation.
/// `anim_duration` must be finite and strictly positive (see `AnimationClip`'s invariant), so
/// this never divides by zero or produces a non-finite result from a finite input.
pub fn advance_playback_time(playback_time: f64, dt: f32, anim_duration: f64) -> f64 {
    (playback_time + dt as f64) % anim_duration
}

/// The per-frame, per-animated-object update step: advances `playback_time` in place by `dt` and
/// wraps it modulo the clip's `anim_duration`, then returns one sampled part transform per
/// `bind_pose_transforms` entry, in the same order. Falls back to `bind_pose_transforms`
/// unmodified -- logging a warning -- when `clip` is `None`, or when the clip's per-keyframe part
/// count doesn't match `bind_pose_transforms.len()`, so a missing or mismatched clip can never
/// mis-index or block startup. Self-contained: reads only `clip`/`dt`/`bind_pose_transforms` and
/// writes `playback_time` and its own return value -- no renderer, physics, or scene-graph state.
pub fn animate_object(
    clip: Option<&AnimationClip>,
    playback_time: &mut f64,
    dt: f32,
    bind_pose_transforms: &[[f32; 16]],
    object_label: &str,
) -> Vec<[f32; 16]> {
    let Some(clip) = clip else {
        return bind_pose_transforms.to_vec();
    };
    let clip_part_count = clip.keyframes[0].part_transforms.len();
    if clip_part_count != bind_pose_transforms.len() {
        log::warn!(
            "{object_label}: animation clip part count ({clip_part_count}) does not match bind pose part count ({}); rendering in bind pose",
            bind_pose_transforms.len()
        );
        return bind_pose_transforms.to_vec();
    }
    *playback_time = advance_playback_time(*playback_time, dt, clip.anim_duration);
    sample_pose(clip, *playback_time as f32)
}

/// Composes one part's animated render `model` matrix:
/// `translate(&position) * model_placement * sampled_transform`, where `sampled_transform` is
/// one element of `animate_object`'s per-part return value (or a bind-pose transform, in the
/// fallback case -- the composition is the same either way).
pub fn animated_model_matrix(
    position: Vec3,
    model_placement: Mat4,
    sampled_transform: &[f32; 16],
) -> Mat4 {
    translate(&position) * model_placement * Mat4::from_slice(sampled_transform)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transform(fill: f32) -> [f32; 16] {
        [fill; 16]
    }

    fn clip(anim_duration: f64, keyframes: Vec<(f32, Vec<[f32; 16]>)>) -> AnimationClip {
        AnimationClip {
            anim_duration,
            keyframes: keyframes
                .into_iter()
                .map(|(key_time, part_transforms)| Keyframe {
                    key_time,
                    part_transforms,
                })
                .collect(),
        }
    }

    #[test]
    fn sample_pose_returns_exact_keyframe_transforms_at_its_own_key_time() {
        let c = clip(
            2.0,
            vec![
                (0.0, vec![transform(1.0)]),
                (1.0, vec![transform(2.0)]),
                (2.0, vec![transform(3.0)]),
            ],
        );
        assert_eq!(sample_pose(&c, 1.0), vec![transform(2.0)]);
    }

    #[test]
    fn sample_pose_interpolates_componentwise_at_the_midpoint() {
        let c = clip(
            1.0,
            vec![(0.0, vec![transform(0.0)]), (1.0, vec![transform(10.0)])],
        );
        let pose = sample_pose(&c, 0.5);
        assert_eq!(pose.len(), 1);
        for value in pose[0] {
            assert!(value.is_finite());
            assert!((value - 5.0).abs() < 1e-6);
        }
    }

    #[test]
    fn sample_pose_clamps_before_the_first_and_after_the_last_keyframe() {
        let c = clip(
            1.0,
            vec![(0.25, vec![transform(1.0)]), (0.75, vec![transform(9.0)])],
        );
        assert_eq!(sample_pose(&c, -5.0), vec![transform(1.0)]);
        assert_eq!(sample_pose(&c, 0.0), vec![transform(1.0)]);
        assert_eq!(sample_pose(&c, 0.75), vec![transform(9.0)]);
        assert_eq!(sample_pose(&c, 100.0), vec![transform(9.0)]);
    }

    #[test]
    fn sample_pose_on_a_single_keyframe_clip_is_constant_before_at_and_after() {
        let c = clip(5.0, vec![(2.0, vec![transform(7.0)])]);
        assert_eq!(sample_pose(&c, -1.0), vec![transform(7.0)]);
        assert_eq!(sample_pose(&c, 2.0), vec![transform(7.0)]);
        assert_eq!(sample_pose(&c, 50.0), vec![transform(7.0)]);
    }

    #[test]
    fn sample_pose_at_a_keyframe_matching_the_bind_pose_equals_the_bind_pose() {
        let bind_pose = transform(0.0);
        let mut identity_like = bind_pose;
        identity_like[0] = 1.0; // arbitrary distinguishing marker shared by bind pose and keyframe
        let c = clip(
            1.0,
            vec![(0.0, vec![identity_like]), (1.0, vec![transform(3.0)])],
        );
        assert_eq!(sample_pose(&c, 0.0), vec![identity_like]);
    }

    #[test]
    fn advance_playback_time_wraps_modulo_anim_duration() {
        let wrapped = advance_playback_time(1.0, 0.5, 1.0); // 1.5 total, duration 1.0
        assert!((wrapped - 0.5).abs() < 1e-9);
    }

    #[test]
    fn advancing_twice_by_dt_matches_advancing_once_by_two_dt() {
        let duration = 10.0;
        let dt = 0.4_f32;
        let twice = advance_playback_time(advance_playback_time(0.0, dt, duration), dt, duration);
        let once = advance_playback_time(0.0, dt * 2.0, duration);
        assert!((twice - once).abs() < 1e-6);
    }

    #[test]
    fn animate_object_falls_back_to_bind_pose_when_clip_is_none() {
        let bind_pose = vec![transform(1.0), transform(2.0)];
        let mut playback_time = 0.0;
        let result = animate_object(None, &mut playback_time, 0.1, &bind_pose, "test");
        assert_eq!(result, bind_pose);
        assert_eq!(playback_time, 0.0); // untouched when there's no clip to advance
    }

    #[test]
    fn animate_object_falls_back_to_bind_pose_when_part_counts_mismatch() {
        let c = clip(1.0, vec![(0.0, vec![transform(9.0)])]); // 1 part
        let bind_pose = vec![transform(1.0), transform(2.0)]; // 2 parts -- mismatch
        let mut playback_time = 0.0;
        let result = animate_object(Some(&c), &mut playback_time, 0.1, &bind_pose, "test");
        assert_eq!(result, bind_pose);
    }

    #[test]
    fn animate_object_does_not_panic_when_bind_pose_is_empty_and_clip_mismatches() {
        let c = clip(1.0, vec![(0.0, vec![transform(9.0)])]); // 1 part
        let bind_pose: Vec<[f32; 16]> = vec![]; // 0 parts
        let mut playback_time = 0.0;
        let result = animate_object(Some(&c), &mut playback_time, 0.1, &bind_pose, "test");
        assert!(result.is_empty());
    }

    #[test]
    fn animate_object_advances_and_samples_when_clip_matches() {
        let c = clip(
            2.0,
            vec![(0.0, vec![transform(0.0)]), (2.0, vec![transform(20.0)])],
        );
        let bind_pose = vec![transform(999.0)];
        let mut playback_time = 0.0;
        let result = animate_object(Some(&c), &mut playback_time, 1.0, &bind_pose, "test");
        assert!((playback_time - 1.0).abs() < 1e-9);
        assert_eq!(result.len(), 1);
        for value in result[0] {
            assert!((value - 10.0).abs() < 1e-5);
        }
    }

    #[test]
    fn animated_model_matrix_composes_translate_placement_and_mesh_transform() {
        let position = Vec3::new(1.0, 2.0, 3.0);
        let placement = Mat4::IDENTITY;
        let identity: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let model = animated_model_matrix(position, placement, &identity);
        let expected = translate(&position);
        assert_eq!(model.as_slice(), expected.as_slice());
    }
}
