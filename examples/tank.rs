use m2s2_rust_vulkan::math::{
    look_at, perspective, rotate, to_radians, translate, Mat4, Vec2, Vec3, Vec4,
};
use m2s2_rust_vulkan::{
    init_logging, model, Camera, Diagnostics, DirectionalLight, Index, Material, MeshId, Object,
    TextDraw, Vertex, VulkanRenderer,
};
use std::collections::HashSet;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::event::{ElementState, Event, WindowEvent};
use winit::event_loop::{ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::WindowBuilder;

// Confirmed by inspecting the real `model::load_gltf` output against `tank.glb` (spec 023): the
// multi-primitive relaxation turns `Tank_Gun` (1 primitive), `Tank_body` (5), and `Tank_Turret` (3)
// into 9 total `LoadedMesh` entries at these contiguous indices; `6..8` (the two ignored
// TrackMesh.L/R siblings) is never read.
const GUN_MESH_RANGE: Range<usize> = 0..1;
const CHASSIS_MESH_RANGE: Range<usize> = 1..6;
const TURRET_MESH_RANGE: Range<usize> = 8..11;

// Chassis/turret/barrel tuning, sized against the asset's own measured world-space bounding box
// (~17 x 7.5 x 10 units, found by transforming every selected mesh's vertices through its real
// world_transform during implementation) — the same approach examples/model.rs's MOVE_SPEED comment
// used for Mecha-Ziu.
const CHASSIS_MOVE_SPEED: f32 = 6.0; // world units/second (W/S)
const CHASSIS_TURN_SPEED: f32 = 0.8; // radians/second (A/D)
const TURRET_YAW_SPEED: f32 = 1.2; // radians/second (Left/Right arrows)
const BARREL_PITCH_SPEED: f32 = 0.6; // radians/second (Up/Down arrows)
const BARREL_MIN_PITCH_DEG: f32 = -10.0; // depression
const BARREL_MAX_PITCH_DEG: f32 = 20.0; // elevation
const MAX_INPUT_DELTA: Duration = Duration::from_millis(100);

// Ground reference grid: a rigid chase camera that follows only `chassis_pos` moves in lockstep
// with the tank, so without *some* fixed-world geometry to show relative motion against, driving
// and turning can look static even though the chassis/camera math is correct (see spec 023's
// Outcome — this is exactly the issue a human playtester caught). A flat checkerboard quad, large
// enough to stay in frame during normal driving, serves as that fixed reference — same technique
// `examples/cube.rs`'s ground quad already uses (a procedural checker texture on one quad), just
// larger and with a visible grid cadence instead of one flat color.
const GROUND_HALF_EXTENT: f32 = 60.0; // quad spans -60..60 on X and Z
const GROUND_HEIGHT: f32 = -4.0; // comfortably below the tank's measured ~7.5-unit bounding height
const GROUND_CHECKER_TEXTURE_SIZE: u32 = 256;
const GROUND_CHECKER_SQUARES_PER_SIDE: u32 = 20; // ~6-unit world squares across the 120-unit quad

// Chase camera offset, fixed in world space (not rotated by chassis_heading): behind along -Z
// (chassis_heading's forward is +Z at heading 0) and above, far enough back to frame the
// ~17-unit-wide tank. Deliberately NOT chassis-pivot-rotated — an earlier version expressed this
// in the chassis's own local frame (rotating with heading), but that makes a rigidly-attached
// camera unable to show the chassis turning at all (camera and tank spin together, so their
// on-screen relative appearance never changes). Following only chassis_pos (not chassis_pivot)
// keeps the camera's view direction world-fixed, so turning is visible.
const CHASE_CAMERA_WORLD_OFFSET: Vec3 = Vec3::new(0.0, 9.0, -22.0);

// A fixed rotation about world Y correcting a mismatch between the asset's authored orientation
// and this example's forward convention (chassis_heading = 0 means facing world +Z, matching the
// chase camera's viewing direction). Determined from the `Tank_Gun` mesh's own vertex data: its
// local bounding box is sharply asymmetric along X (-0.0928..0.0003, confirmed by inspecting the
// raw glTF), i.e. the barrel protrudes almost entirely toward -X from its pivot at the mount end —
// so -X is the muzzle direction, both in the mesh's raw local space and after
// `part_local_correction` (whose rotation is about X, leaving the X component's sign unchanged).
// Composing `rotate(Y, 90 degrees)` with that -X muzzle direction yields +Z (`cos(90)=0,
// sin(90)=1` in `rotate`'s confirmed X-basis mapping (cos th, 0, -sin th)`, negated for -X),
// matching chassis_heading=0's forward and the camera's fixed viewing direction. Applied once,
// folded into `part_local_correction` below, so it affects chassis/turret/gun identically — the
// turret faces the same way as the chassis at `turret_yaw = 0`, and the gun points the same way at
// `turret_yaw = 0, gun_pitch = 0`, exactly as a real tank's unrotated turret/gun would.
const MODEL_FORWARD_ALIGNMENT_RADIANS: f32 = std::f32::consts::FRAC_PI_2;

const INITIAL_CHASSIS_POS: Vec3 = Vec3::new(0.0, 0.0, 0.0);
const INITIAL_CHASSIS_HEADING: f32 = 0.0;
const INITIAL_TURRET_YAW: f32 = 0.0;
const INITIAL_GUN_PITCH: f32 = 0.0;

/// Held-key input for chassis/turret/barrel control (spec 023 claims WASD + both arrow pairs
/// entirely; there is no decoupled free-fly camera here, unlike `cube.rs`/`model.rs`).
struct TankInput {
    held: HashSet<KeyCode>,
    focused: bool,
}

impl TankInput {
    fn set_focus(&mut self, focused: bool) {
        self.focused = focused;
        if !focused {
            self.held.clear();
        }
    }

    fn set_key(&mut self, key: KeyCode, state: ElementState) {
        match state {
            ElementState::Pressed if self.focused => {
                self.held.insert(key);
            }
            ElementState::Released => {
                self.held.remove(&key);
            }
            _ => {}
        }
    }

    fn delta(&self, elapsed: Duration) -> f32 {
        if self.focused {
            elapsed.min(MAX_INPUT_DELTA).as_secs_f32()
        } else {
            0.0
        }
    }
}

/// Reads the translation column (world-space pivot position) out of a baked `world_transform`,
/// per spec 023 — translation is additive and independent of the 3x3 rotation/scale block, so this
/// is unaffected by `PART_LOCAL_CORRECTION` below.
fn translation_of(m: &Mat4) -> Vec3 {
    Vec3::new(
        m.get(0, 3).expect("4x4 matrix has column 3"),
        m.get(1, 3).expect("4x4 matrix has column 3"),
        m.get(2, 3).expect("4x4 matrix has column 3"),
    )
}

/// The shared 3x3 rotation/scale block (a x100 scale composed with a -90 degree rotation about X,
/// an FBX->glTF import artifact) with translation zeroed, per spec 023's `PART_LOCAL_CORRECTION`.
fn extract_part_local_correction(world_transform: &Mat4) -> Mat4 {
    let mut m = *world_transform;
    m.set(0, 3, 0.0);
    m.set(1, 3, 0.0);
    m.set(2, 3, 0.0);
    m
}

/// Rotates a direction/offset vector by a rotation matrix (w=0, so any translation on `m` — there
/// is none here — would be ignored). Used to keep `turret_offset`/`gun_offset_from_turret`
/// consistent with `MODEL_FORWARD_ALIGNMENT_RADIANS`: that alignment rotates each part's own
/// *geometry* (folded into `part_local_correction`), and without also rotating the offsets that
/// place child parts relative to their parent, the turret/gun would end up positioned as if the
/// chassis/turret had never been realigned — visibly off to the wrong side, not just facing the
/// wrong way. Found via a playtest screenshot showing exactly that (turret shifted toward one
/// corner, barrel crossing diagonally over the hull instead of pointing forward off it).
fn rotate_direction(m: &Mat4, v: &Vec3) -> Vec3 {
    let r = *m * Vec4::new(v[0], v[1], v[2], 0.0);
    Vec3::new(r[0], r[1], r[2])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    init_logging();

    log::info!("Creating window...");
    let event_loop = EventLoop::new()?;
    let window = Arc::new(
        WindowBuilder::new()
            .with_title("M2S2 Vulkan Scene Graph (Tank)")
            .with_inner_size(winit::dpi::LogicalSize::new(1024, 768))
            .build(&event_loop)?,
    );

    log::info!("Initializing Vulkan renderer...");
    let size = window.inner_size();
    let mut renderer = VulkanRenderer::with_window(Arc::clone(&window), (size.width, size.height))?;

    // Spec 023: hierarchy composition is the caller's job, not the library's. load_gltf returns
    // plain geometry/transform/texture-reference data (spec 020); this example turns three of its
    // ranges into renderer resources and composes chassis->turret->barrel itself, every frame.
    let asset_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/assets/tank/tank.glb");
    let loaded = model::load_gltf(&asset_path)?;

    let mut texture_ids = Vec::with_capacity(loaded.textures.len());
    for texture in &loaded.textures {
        let decoder = png::Decoder::new(std::io::Cursor::new(&texture.bytes));
        let mut reader = decoder.read_info()?;
        let mut pixels = vec![0u8; reader.output_buffer_size()];
        reader.next_frame(&mut pixels)?;
        let info = reader.info();
        texture_ids.push(renderer.create_texture(&pixels, info.width, info.height)?);
    }

    // One (mesh, material) pair per selected `LoadedMesh` (one per primitive).
    type Part = (MeshId, Material);

    // Scoped so the closure's exclusive borrow of `renderer` ends before it's used again below
    // (set_directional_light, render_objects_with_text).
    let (chassis_parts, turret_parts, gun_parts): (Vec<Part>, Vec<Part>, Vec<Part>) = {
        let mut create_part = |index: usize| -> Result<Part, Box<dyn std::error::Error>> {
            let loaded_mesh = &loaded.meshes[index];
            let mesh = renderer.create_mesh(&loaded_mesh.vertices, &loaded_mesh.indices)?;
            let material = Material {
                texture: loaded_mesh.texture.map(|i| texture_ids[i]),
                base_color: loaded_mesh.base_color_factor,
                ..Default::default()
            };
            Ok((mesh, material))
        };
        (
            CHASSIS_MESH_RANGE
                .map(&mut create_part)
                .collect::<Result<_, _>>()?,
            TURRET_MESH_RANGE
                .map(&mut create_part)
                .collect::<Result<_, _>>()?,
            GUN_MESH_RANGE
                .map(&mut create_part)
                .collect::<Result<_, _>>()?,
        )
    };
    log::info!(
        "Loaded {} chassis + {} turret + {} gun parts from {}",
        chassis_parts.len(),
        turret_parts.len(),
        gun_parts.len(),
        asset_path.display()
    );

    // Hierarchy offsets and the shared part-local correction, derived once from the loaded data
    // (spec 023) rather than from the raw glTF node numbers.
    let turret_world_transform = &loaded.meshes[TURRET_MESH_RANGE.start].world_transform;
    let gun_world_transform = &loaded.meshes[GUN_MESH_RANGE.start].world_transform;
    let model_forward_alignment =
        rotate(&Vec3::new(0.0, 1.0, 0.0), MODEL_FORWARD_ALIGNMENT_RADIANS);
    // Both offsets are rotated by the same alignment as the geometry (see `rotate_direction`'s
    // doc comment) — otherwise the turret/gun would be placed as if the chassis/turret had never
    // been realigned, even though their own meshes now render rotated.
    let turret_offset = rotate_direction(
        &model_forward_alignment,
        &translation_of(turret_world_transform),
    );
    let gun_offset_from_turret = rotate_direction(
        &model_forward_alignment,
        &(translation_of(gun_world_transform) - translation_of(turret_world_transform)),
    );
    let part_local_correction =
        model_forward_alignment * extract_part_local_correction(gun_world_transform);

    // Ground reference grid (see the constants' comment above for why this exists). One flat quad,
    // normal up (+Y), spanning the full checker texture's UV range once (no tiling — the sampler is
    // CLAMP_TO_EDGE, same constraint `examples/cube.rs`'s ground quad already works within), so the
    // grid cadence comes entirely from how many checker squares are baked into the texture, not from
    // UV repetition.
    fn checker_grid(size: u32, squares_per_side: u32, a: [u8; 4], b: [u8; 4]) -> Vec<u8> {
        let square = size / squares_per_side;
        let mut px = vec![0u8; (size * size * 4) as usize];
        for y in 0..size {
            for x in 0..size {
                let color = if ((x / square) + (y / square)).is_multiple_of(2) {
                    a
                } else {
                    b
                };
                let idx = ((y * size + x) * 4) as usize;
                px[idx..idx + 4].copy_from_slice(&color);
            }
        }
        px
    }
    let ground_texture = renderer.create_texture(
        &checker_grid(
            GROUND_CHECKER_TEXTURE_SIZE,
            GROUND_CHECKER_SQUARES_PER_SIDE,
            [70, 90, 70, 255],
            [95, 115, 95, 255],
        ),
        GROUND_CHECKER_TEXTURE_SIZE,
        GROUND_CHECKER_TEXTURE_SIZE,
    )?;
    let e = GROUND_HALF_EXTENT;
    let ground_vertices = [
        Vertex {
            position: Vec3::new(-e, GROUND_HEIGHT, e),
            color: Vec3::new(1.0, 1.0, 1.0),
            uv: Vec2::new(0.0, 0.0),
            normal: Vec3::new(0.0, 1.0, 0.0),
        },
        Vertex {
            position: Vec3::new(e, GROUND_HEIGHT, e),
            color: Vec3::new(1.0, 1.0, 1.0),
            uv: Vec2::new(1.0, 0.0),
            normal: Vec3::new(0.0, 1.0, 0.0),
        },
        Vertex {
            position: Vec3::new(e, GROUND_HEIGHT, -e),
            color: Vec3::new(1.0, 1.0, 1.0),
            uv: Vec2::new(1.0, 1.0),
            normal: Vec3::new(0.0, 1.0, 0.0),
        },
        Vertex {
            position: Vec3::new(-e, GROUND_HEIGHT, -e),
            color: Vec3::new(1.0, 1.0, 1.0),
            uv: Vec2::new(0.0, 1.0),
            normal: Vec3::new(0.0, 1.0, 0.0),
        },
    ];
    let ground_indices: [Index; 6] = [0, 1, 2, 2, 3, 0];
    let ground_mesh = renderer.create_mesh(&ground_vertices, &ground_indices)?;
    let ground_object = Object {
        mesh: ground_mesh,
        model: Mat4::IDENTITY,
        material: Material {
            texture: Some(ground_texture),
            ..Default::default()
        },
        transparent: false,
    };

    renderer.set_directional_light(DirectionalLight {
        direction: Vec3::new(-0.4, -1.0, -0.3),
        color: Vec3::new(0.9, 0.88, 0.85),
        ambient: Vec3::new(0.15, 0.15, 0.17),
    })?;

    let mut last_frame = Instant::now();
    let mut diagnostics = Diagnostics::default();
    let mut show_diagnostics = true;

    let mut chassis_pos = INITIAL_CHASSIS_POS;
    let mut chassis_heading = INITIAL_CHASSIS_HEADING;
    let mut turret_yaw = INITIAL_TURRET_YAW;
    let mut gun_pitch = INITIAL_GUN_PITCH;
    let mut input = TankInput {
        held: HashSet::new(),
        focused: true,
    };

    log::info!("Starting render loop...");
    event_loop.run(move |event, elwt| {
        elwt.set_control_flow(ControlFlow::Poll);

        match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                log::info!("Window close requested");
                elwt.exit();
            }
            Event::WindowEvent {
                event: WindowEvent::Resized(physical_size),
                ..
            } => {
                renderer.resize((physical_size.width, physical_size.height));
            }
            Event::WindowEvent {
                event: WindowEvent::Focused(focused),
                ..
            } => {
                input.set_focus(focused);
            }
            Event::WindowEvent {
                event: WindowEvent::KeyboardInput { event, .. },
                ..
            } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    input.set_key(code, event.state);
                    if event.state == ElementState::Pressed && input.focused && !event.repeat {
                        match code {
                            KeyCode::F3 => show_diagnostics = !show_diagnostics,
                            KeyCode::KeyR => {
                                chassis_pos = INITIAL_CHASSIS_POS;
                                chassis_heading = INITIAL_CHASSIS_HEADING;
                                turret_yaw = INITIAL_TURRET_YAW;
                                gun_pitch = INITIAL_GUN_PITCH;
                            }
                            _ => {}
                        }
                    }
                }
            }
            Event::AboutToWait => {
                let now = Instant::now();
                let frame_dt = now.duration_since(last_frame);
                diagnostics.update(frame_dt);
                last_frame = now;
                let dt = input.delta(frame_dt);
                let size = window.inner_size();
                if size.width == 0 || size.height == 0 {
                    return; // minimized
                }
                let aspect = size.width as f32 / size.height as f32;

                // A/D turn the chassis; W/S drive it forward/back along its own heading.
                if input.held.contains(&KeyCode::KeyA) {
                    chassis_heading -= CHASSIS_TURN_SPEED * dt;
                }
                if input.held.contains(&KeyCode::KeyD) {
                    chassis_heading += CHASSIS_TURN_SPEED * dt;
                }
                let (heading_sin, heading_cos) = chassis_heading.sin_cos();
                let chassis_forward = Vec3::new(heading_sin, 0.0, heading_cos);
                if input.held.contains(&KeyCode::KeyW) {
                    chassis_pos = chassis_pos + chassis_forward * (CHASSIS_MOVE_SPEED * dt);
                }
                if input.held.contains(&KeyCode::KeyS) {
                    chassis_pos = chassis_pos - chassis_forward * (CHASSIS_MOVE_SPEED * dt);
                }

                // Left/Right arrows yaw the turret relative to the chassis, free 360 degrees.
                if input.held.contains(&KeyCode::ArrowLeft) {
                    turret_yaw -= TURRET_YAW_SPEED * dt;
                }
                if input.held.contains(&KeyCode::ArrowRight) {
                    turret_yaw += TURRET_YAW_SPEED * dt;
                }

                // Up/Down arrows pitch the barrel relative to the turret, clamped to the asset's
                // depression/elevation limits.
                if input.held.contains(&KeyCode::ArrowUp) {
                    gun_pitch += BARREL_PITCH_SPEED * dt;
                }
                if input.held.contains(&KeyCode::ArrowDown) {
                    gun_pitch -= BARREL_PITCH_SPEED * dt;
                }
                gun_pitch = gun_pitch.clamp(
                    to_radians(BARREL_MIN_PITCH_DEG),
                    to_radians(BARREL_MAX_PITCH_DEG),
                );

                // The scene-graph proof point (spec 023): three pivot matrices, each composed from
                // its parent, with no library-owned hierarchy type involved.
                let chassis_pivot =
                    translate(&chassis_pos) * rotate(&Vec3::new(0.0, 1.0, 0.0), chassis_heading);
                let turret_pivot = chassis_pivot
                    * translate(&turret_offset)
                    * rotate(&Vec3::new(0.0, 1.0, 0.0), turret_yaw);
                // Pitches about local X, not Z. `part_local_correction` now includes the model-
                // forward alignment (`rotate(Y, 90 degrees)`, see that constant's comment): the
                // barrel's long axis sat along local X right after the FBX-import correction alone,
                // but that extra 90-degree Y rotation carries X onto Z (`rotate(Y,90)` maps
                // `(1,0,0)` to `(0,0,-1)`) before this pitch rotation ever sees the vertices — so
                // the long axis this pitch rotation actually acts on is Z, not X. Pitching about
                // whichever axis the barrel currently points along is always the one that produces
                // an invisible roll instead of a visible tilt; X is the axis perpendicular to both
                // the now-Z-aligned barrel and world up (Y), which is why it's correct here even
                // though it looks identical to the pre-alignment formula — the meaning changed
                // along with what "local X" refers to after the alignment was added.
                let gun_pivot = turret_pivot
                    * translate(&gun_offset_from_turret)
                    * rotate(&Vec3::new(1.0, 0.0, 0.0), gun_pitch);

                let mut objects = Vec::with_capacity(
                    chassis_parts.len() + turret_parts.len() + gun_parts.len() + 1,
                );
                let chassis_model = chassis_pivot * part_local_correction;
                for (mesh, material) in &chassis_parts {
                    objects.push(Object {
                        mesh: *mesh,
                        model: chassis_model,
                        material: *material,
                        transparent: false,
                    });
                }
                let turret_model = turret_pivot * part_local_correction;
                for (mesh, material) in &turret_parts {
                    objects.push(Object {
                        mesh: *mesh,
                        model: turret_model,
                        material: *material,
                        transparent: false,
                    });
                }
                let gun_model = gun_pivot * part_local_correction;
                for (mesh, material) in &gun_parts {
                    objects.push(Object {
                        mesh: *mesh,
                        model: gun_model,
                        material: *material,
                        transparent: false,
                    });
                }
                objects.push(ground_object);

                // Chase camera: follows chassis_pos with a world-fixed offset (not rotated by
                // chassis_heading) and always re-aims at the chassis via look_at — stays behind
                // the tank along world Z, looking down the Z axis at it, rather than spinning
                // around with the chassis's own heading.
                let camera_position = chassis_pos + CHASE_CAMERA_WORLD_OFFSET;
                let view = look_at(&camera_position, &chassis_pos, &Vec3::new(0.0, 1.0, 0.0));
                let proj = perspective(to_radians(45.0), aspect, 0.1, 500.0);

                let diagnostic_text = diagnostics.format(&renderer.stats(), camera_position);
                let text = [TextDraw {
                    text: &diagnostic_text,
                    position: Vec2::new(12.0, 12.0),
                    scale: window.scale_factor() as f32,
                    color: Vec4::new(1.0, 1.0, 1.0, 1.0),
                }];
                let text = if show_diagnostics { &text[..] } else { &[] };
                let camera = Camera {
                    view,
                    proj,
                    position: camera_position,
                };
                if let Err(e) = renderer.render_objects_with_text(&objects, camera, text) {
                    log::error!("Render error: {e}");
                    elwt.exit();
                }
            }
            _ => {}
        }
    })?;

    Ok(())
}
