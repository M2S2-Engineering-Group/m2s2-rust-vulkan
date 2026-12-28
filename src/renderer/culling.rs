//! Pure-math frustum culling: no Vulkan calls, unit-testable without a GPU (see
//! `device.rs`/`swapchain.rs` for the same rationale). See spec 022.
use super::mesh::{self, LocalBounds, StoredMesh};
use super::scene::Object;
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

/// Transform a local-space sphere into world space by `model`: `center` moves as a point;
/// `radius` scales by the Frobenius norm of `model`'s upper-left 3x3 (`sqrt` of the sum of every
/// entry squared). The Frobenius norm is always `>=` the matrix's largest singular value (the
/// true maximum stretch any unit vector can receive), so this is conservative for *any* 3x3, not
/// just the orthogonal-column case (rotation composed with scale) -- a sheared matrix (e.g.
/// `rotate * scale * rotate` in an order that doesn't keep the columns orthogonal) would make the
/// cheaper "largest column length" bound fall slightly short of the true stretch, a real false
/// cull. The looser Frobenius bound costs a little culling tightness, never correctness.
fn transform_sphere(center: Vec3, radius: f32, model: Mat4) -> (Vec3, f32) {
    let get = |r: usize, c: usize| model.get(r, c).expect("4x4 matrix has every entry");
    let scale = (0..3)
        .flat_map(|r| (0..3).map(move |c| get(r, c) * get(r, c)))
        .sum::<f32>()
        .sqrt();
    let world_center = Vec3::new(
        get(0, 0) * center.x() + get(0, 1) * center.y() + get(0, 2) * center.z() + get(0, 3),
        get(1, 0) * center.x() + get(1, 1) * center.y() + get(1, 2) * center.z() + get(1, 3),
        get(2, 0) * center.x() + get(2, 1) * center.y() + get(2, 2) * center.z() + get(2, 3),
    );
    (world_center, radius * scale)
}

/// Transform a local-space AABB into world space by `model`: all 8 corners are transformed as
/// points, then the result is the component-wise min/max of those 8 -- conservative and correct
/// for any rotation, at the cost of looseness vs. a true oriented box.
fn transform_aabb(min: Vec3, max: Vec3, model: Mat4) -> (Vec3, Vec3) {
    let get = |r: usize, c: usize| model.get(r, c).expect("4x4 matrix has every entry");
    let transform_point = |p: Vec3| {
        Vec3::new(
            get(0, 0) * p.x() + get(0, 1) * p.y() + get(0, 2) * p.z() + get(0, 3),
            get(1, 0) * p.x() + get(1, 1) * p.y() + get(1, 2) * p.z() + get(1, 3),
            get(2, 0) * p.x() + get(2, 1) * p.y() + get(2, 2) * p.z() + get(2, 3),
        )
    };
    let xs = [min.x(), max.x()];
    let ys = [min.y(), max.y()];
    let zs = [min.z(), max.z()];
    let mut world_min = Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
    let mut world_max = Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let p = transform_point(Vec3::new(x, y, z));
                world_min = Vec3::new(
                    world_min.x().min(p.x()),
                    world_min.y().min(p.y()),
                    world_min.z().min(p.z()),
                );
                world_max = Vec3::new(
                    world_max.x().max(p.x()),
                    world_max.y().max(p.y()),
                    world_max.z().max(p.z()),
                );
            }
        }
    }
    (world_min, world_max)
}

/// Transform `bounds` into world space by `model` and test it against `frustum`.
pub(crate) fn is_visible(bounds: &LocalBounds, model: Mat4, frustum: &Frustum) -> bool {
    match *bounds {
        LocalBounds::Sphere { center, radius } => {
            let (center, radius) = transform_sphere(center, radius, model);
            frustum.intersects_sphere(center, radius)
        }
        LocalBounds::Aabb { min, max } => {
            let (min, max) = transform_aabb(min, max, model);
            frustum.intersects_aabb(min, max)
        }
    }
}

/// Compute, for each of `objects` in order, whether its mesh's bounding volume intersects the
/// frustum built from `view_proj` -- a same-length mask, not a compacted list: `command.rs`'s
/// `emit_object_draws` shares one instance buffer between the shadow pass (which must keep
/// drawing every object, full stop -- see spec 022's non-goals) and the main pass, so the main
/// pass's object *positions* in that buffer can't change, only which of them it draws. Every
/// `object.mesh` must already have been validated by the caller (same "already validated above"
/// precedent as `command::emit_object_draws`'s own `resolve` closure) -- an invalid handle is
/// never silently dropped here, it panics, because validation is required to run first and
/// reject the whole frame before this is ever called.
pub(crate) fn visible_mask(
    objects: &[Object],
    view_proj: Mat4,
    owner: u64,
    meshes: &[StoredMesh],
) -> Vec<bool> {
    let frustum = Frustum::from_view_proj(view_proj);
    objects
        .iter()
        .map(|object| {
            let stored = mesh::resolve_mesh(object.mesh, owner, meshes)
                .expect("object handles were validated above, before this point was reached");
            is_visible(&stored.bounds, object.model, &frustum)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{is_visible, transform_aabb, transform_sphere, visible_mask, Frustum};
    use crate::math::{
        look_at, perspective, rotate, to_radians, translate, Mat4, Transform4x4, Vec3, Vector3Ops,
    };
    use crate::renderer::buffer::Buffer;
    use crate::renderer::command::{self, ObjectCommand};
    use crate::renderer::material::Material;
    use crate::renderer::mesh::{self, LocalBounds};
    use crate::renderer::scene::Object;
    use ash::vk;
    use ash::vk::Handle;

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

    fn test_view_proj() -> Mat4 {
        let view = look_at(
            &Vec3::new(0.0, 0.0, 5.0),
            &Vec3::new(0.0, 0.0, 0.0),
            &Vec3::new(0.0, 1.0, 0.0),
        );
        let proj = perspective(to_radians(90.0), 1.0, 0.1, 100.0);
        proj * view
    }

    fn stored_mesh_with_bounds(bounds: LocalBounds) -> mesh::StoredMesh {
        mesh::StoredMesh {
            vertex_buffer: Buffer::test_fixture(vk::Buffer::from_raw(0x1000)),
            index_buffer: Buffer::test_fixture(vk::Buffer::from_raw(0x1001)),
            index_count: 3,
            bounds,
        }
    }

    #[test]
    fn visible_mask_marks_only_in_frustum_objects_true_in_order() {
        let owner = crate::renderer::handle::next_owner_id();
        let meshes = [stored_mesh_with_bounds(LocalBounds::Sphere {
            center: Vec3::new(0.0, 0.0, 0.0),
            radius: 0.1,
        })];
        let mesh_id = mesh::MeshId::new(owner, 0);

        let near = Object {
            model: Mat4::IDENTITY,
            mesh: mesh_id,
            material: Material::default(),
            transparent: false,
        };
        let far = Object {
            model: translate(&Vec3::new(1000.0, 0.0, 0.0)),
            mesh: mesh_id,
            material: Material::default(),
            transparent: false,
        };
        let objects = [near, far, near]; // visible, culled, visible

        let mask = visible_mask(&objects, test_view_proj(), owner, &meshes);
        assert_eq!(mask, [true, false, true]);
    }

    #[test]
    fn a_culled_object_breaks_a_run_but_consecutive_survivors_still_batch() {
        // Review Focus: `emit_object_draws` shares one instance buffer between the shadow pass
        // (always draws every object -- spec 022's non-goals) and the main pass, so a culled
        // object's buffer slot can't be compacted away. It must break a same-mesh run exactly
        // like a mesh/texture change would (no single instanced draw can skip an instance in the
        // middle) -- but two VISIBLE objects that are already consecutive (no culled object
        // between them) must still batch into one draw, same as without culling.
        let owner = crate::renderer::handle::next_owner_id();
        let meshes = [stored_mesh_with_bounds(LocalBounds::Sphere {
            center: Vec3::new(0.0, 0.0, 0.0),
            radius: 0.1,
        })];
        let mesh_id = mesh::MeshId::new(owner, 0);
        let near = Object {
            model: Mat4::IDENTITY,
            mesh: mesh_id,
            material: Material::default(),
            transparent: false,
        };
        let far = Object {
            model: translate(&Vec3::new(1000.0, 0.0, 0.0)),
            mesh: mesh_id,
            material: Material::default(),
            transparent: false,
        };
        // near, near (consecutive, same mesh, both visible), far (culled).
        let objects = [near, near, far];
        let mask = visible_mask(&objects, test_view_proj(), owner, &meshes);
        assert_eq!(mask, [true, true, false]);

        let white = vk::DescriptorSet::from_raw(0x10);
        let mut draw_calls = 0usize;
        let mut instances = 0usize;
        command::emit_object_draws(
            &objects,
            Some(&mask),
            owner,
            &meshes,
            &[],
            white,
            vk::Buffer::null(),
            |cmd| {
                if let ObjectCommand::DrawIndexed { instance_count, .. } = cmd {
                    draw_calls += 1;
                    instances += instance_count as usize;
                }
            },
        );
        // One draw call covering both visible instances; the culled third object contributes
        // nothing.
        assert_eq!(draw_calls, 1);
        assert_eq!(instances, 2);
    }

    #[test]
    fn a_culled_object_in_the_middle_of_a_run_splits_it_into_two_draws() {
        // The inverse case: when the culled object sits BETWEEN two surviving same-mesh objects
        // (not merely at the end), each survivor gets its own draw call, since they're no longer
        // instance-contiguous in the shared buffer.
        let owner = crate::renderer::handle::next_owner_id();
        let meshes = [stored_mesh_with_bounds(LocalBounds::Sphere {
            center: Vec3::new(0.0, 0.0, 0.0),
            radius: 0.1,
        })];
        let mesh_id = mesh::MeshId::new(owner, 0);
        let near = Object {
            model: Mat4::IDENTITY,
            mesh: mesh_id,
            material: Material::default(),
            transparent: false,
        };
        let far = Object {
            model: translate(&Vec3::new(1000.0, 0.0, 0.0)),
            mesh: mesh_id,
            material: Material::default(),
            transparent: false,
        };
        let objects = [near, far, near];
        let mask = visible_mask(&objects, test_view_proj(), owner, &meshes);
        assert_eq!(mask, [true, false, true]);

        let white = vk::DescriptorSet::from_raw(0x10);
        let mut draw_calls = 0usize;
        let mut instances = 0usize;
        command::emit_object_draws(
            &objects,
            Some(&mask),
            owner,
            &meshes,
            &[],
            white,
            vk::Buffer::null(),
            |cmd| {
                if let ObjectCommand::DrawIndexed { instance_count, .. } = cmd {
                    draw_calls += 1;
                    instances += instance_count as usize;
                }
            },
        );
        assert_eq!(draw_calls, 2);
        assert_eq!(instances, 2);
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

    #[test]
    fn transform_sphere_scales_radius_by_largest_axis_conservatively() {
        // Non-uniform scale (1, 1, 3) composed with a 45-degree rotation about Y: the true max
        // extent along any axis is 3x the local radius, never less.
        let model = rotate(&Vec3::new(0.0, 1.0, 0.0), to_radians(45.0))
            * Mat4::scale(Vec3::new(1.0, 1.0, 3.0));
        let (_, radius) = transform_sphere(Vec3::new(0.0, 0.0, 0.0), 1.0, model);
        assert!(radius >= 3.0 - 1e-4);
    }

    #[test]
    fn transform_sphere_is_conservative_under_shear_not_just_trs() {
        // A sheared matrix (non-orthogonal columns) is reachable by any caller composing
        // rotate*scale*rotate in a different order than this engine's own TRS helpers happen to
        // produce. Column-length scaling (sufficient for TRS, where columns stay orthogonal)
        // underestimates the true max stretch here: the largest column is length
        // sqrt(10^2+1) ~= 10.0499, but the matrix's true largest singular value is ~10.0990 (hand-
        // verified via the 2x2 block's characteristic equation) -- a radius of 10.0499 would be a
        // false cull for a sphere sitting right at that stretch direction's edge of the frustum.
        let mut model = Mat4::IDENTITY;
        model.set(0, 1, 10.0);
        let (_, radius) = transform_sphere(Vec3::new(0.0, 0.0, 0.0), 1.0, model);
        assert!(radius >= 10.099_02 - 1e-4);
    }

    #[test]
    fn transform_aabb_covers_a_rotated_unit_cube_conservatively() {
        let model = rotate(&Vec3::new(0.0, 1.0, 0.0), to_radians(45.0));
        let (min, max) =
            transform_aabb(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0), model);
        // True rotated half-extent along X/Z is sqrt(2) ~= 1.4142; Y is unchanged at 1.0.
        assert!(max.x() >= std::f32::consts::SQRT_2 - 1e-3);
        assert!(max.z() >= std::f32::consts::SQRT_2 - 1e-3);
        assert!((max.y() - 1.0).abs() < 1e-4);
        assert_eq!(min, Vec3::new(-max.x(), -max.y(), -max.z())); // symmetric cube, symmetric rotation about the origin
    }

    #[test]
    fn is_visible_dispatches_sphere_and_aabb_the_same_as_frustum_methods() {
        let frustum = test_frustum();
        let sphere = LocalBounds::Sphere {
            center: Vec3::new(0.0, 0.0, 0.0),
            radius: 0.1,
        };
        let aabb = LocalBounds::Aabb {
            min: Vec3::new(-0.1, -0.1, -0.1),
            max: Vec3::new(0.1, 0.1, 0.1),
        };
        assert!(is_visible(&sphere, Mat4::IDENTITY, &frustum));
        assert!(is_visible(&aabb, Mat4::IDENTITY, &frustum));
        let far_away = translate(&Vec3::new(1000.0, 0.0, 0.0));
        assert!(!is_visible(&sphere, far_away, &frustum));
        assert!(!is_visible(&aabb, far_away, &frustum));
    }
}
