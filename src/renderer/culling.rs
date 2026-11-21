//! Pure-math frustum culling: no Vulkan calls, unit-testable without a GPU (see
//! `device.rs`/`swapchain.rs` for the same rationale). See spec 022.
//! `#[allow(dead_code)]`: not wired into the render path until spec 022's Task 4 -- same
//! ahead-of-first-caller convention `headless.rs` already uses for `create_texture`.
#![allow(dead_code)]
use crate::math::{Mat4, Vec3, Vector3Ops};

/// Plane coefficients with a unit-length `normal`: a world-space point `p` is on the frustum's
/// inside half-space iff `normal.dot(p) + d >= 0`, and that value is then a true world-space
/// distance. Normalization matters here, not just for tidiness -- the sphere test below compares
/// this distance against a world-space `radius`, which is only meaningful once `normal` has unit
/// length (an un-normalized plane -- e.g. the far plane's raw coefficients, whose normal magnitude
/// can be far below 1 -- would make a real `radius` look negligible against it).
struct Plane {
    normal: Vec3,
    d: f32,
}

impl Plane {
    fn normalized(normal: Vec3, d: f32) -> Self {
        let length = normal.length();
        Self {
            normal: Vec3::new(
                normal.x() / length,
                normal.y() / length,
                normal.z() / length,
            ),
            d: d / length,
        }
    }

    fn signed_distance(&self, p: Vec3) -> f32 {
        self.normal.dot(&p) + self.d
    }
}

/// The camera's view frustum as 6 planes, extracted from the combined `proj * view` matrix.
pub(crate) struct Frustum {
    planes: [Plane; 6],
}

impl Frustum {
    /// Extract 6 planes from `view_proj` (row-major, `M * v` with `v` as a column vector -- see
    /// `m2s2-math`'s `matrix/mod.rs::get`/`mat_mul_vec.rs`). Vulkan's `[0,1]` depth range (not
    /// OpenGL's `[-1,1]`) means the near/far planes use the adapted Gribb-Hartmann formulas
    /// `row2` and `row3 - row2`, not `row2 + row3/row3 - row2`.
    pub(crate) fn from_view_proj(view_proj: Mat4) -> Self {
        // (normal, d) per row, un-normalized -- normalization happens once, per combined plane,
        // below.
        let row = |i: usize| -> (Vec3, f32) {
            (
                Vec3::new(
                    view_proj.get(i, 0).expect("4x4 matrix has every row"),
                    view_proj.get(i, 1).expect("4x4 matrix has every row"),
                    view_proj.get(i, 2).expect("4x4 matrix has every row"),
                ),
                view_proj.get(i, 3).expect("4x4 matrix has every row"),
            )
        };
        let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
        let add = |a: (Vec3, f32), b: (Vec3, f32)| {
            Plane::normalized(
                Vec3::new(a.0.x() + b.0.x(), a.0.y() + b.0.y(), a.0.z() + b.0.z()),
                a.1 + b.1,
            )
        };
        let sub = |a: (Vec3, f32), b: (Vec3, f32)| {
            Plane::normalized(
                Vec3::new(a.0.x() - b.0.x(), a.0.y() - b.0.y(), a.0.z() - b.0.z()),
                a.1 - b.1,
            )
        };
        Self {
            planes: [
                add(r3, r0),                   // left
                sub(r3, r0),                   // right
                add(r3, r1),                   // bottom
                sub(r3, r1),                   // top
                Plane::normalized(r2.0, r2.1), // near (z >= 0, Vulkan depth range)
                sub(r3, r2),                   // far (z <= w)
            ],
        }
    }

    /// Conservative: `true` unless `center`/`radius` is fully outside at least one plane.
    pub(crate) fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        self.planes
            .iter()
            .all(|plane| plane.signed_distance(center) >= -radius)
    }

    /// Conservative "positive vertex" test: for each plane, the AABB corner most aligned with
    /// the plane's normal must not be fully outside it.
    pub(crate) fn intersects_aabb(&self, min: Vec3, max: Vec3) -> bool {
        self.planes.iter().all(|plane| {
            let pick = |n: f32, lo: f32, hi: f32| if n >= 0.0 { hi } else { lo };
            let p_vertex = Vec3::new(
                pick(plane.normal.x(), min.x(), max.x()),
                pick(plane.normal.y(), min.y(), max.y()),
                pick(plane.normal.z(), min.z(), max.z()),
            );
            plane.signed_distance(p_vertex) >= 0.0
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Frustum;
    use crate::math::{look_at, perspective, to_radians, Vec3};

    fn test_frustum() -> Frustum {
        // Eye at (0,0,5) looking at the origin, 90-degree vertical FOV, near 0.1, far 100.
        let view = look_at(
            &Vec3::new(0.0, 0.0, 5.0),
            &Vec3::new(0.0, 0.0, 0.0),
            &Vec3::new(0.0, 1.0, 0.0),
        );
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
        assert!(
            test_frustum().intersects_aabb(Vec3::new(-0.1, -0.1, -0.1), Vec3::new(0.1, 0.1, 0.1))
        );
    }

    #[test]
    fn aabb_far_to_the_side_is_culled() {
        assert!(!test_frustum()
            .intersects_aabb(Vec3::new(990.0, -1.0, -1.0), Vec3::new(1010.0, 1.0, 1.0)));
    }

    #[test]
    fn aabb_beyond_far_plane_is_culled() {
        assert!(!test_frustum()
            .intersects_aabb(Vec3::new(-1.0, -1.0, -210.0), Vec3::new(1.0, 1.0, -190.0)));
    }

    #[test]
    fn aabb_straddling_a_side_plane_is_visible() {
        assert!(
            test_frustum().intersects_aabb(Vec3::new(-20.0, -1.0, -1.0), Vec3::new(20.0, 1.0, 1.0))
        );
    }
}
