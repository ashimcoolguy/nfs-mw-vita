//! The vehicle physics over the streamed world's ground: the heightfield, the collision
//! world, the prop boxes and the simulated car.

use std::collections::HashMap;
use std::io::Read;

use blackbox_gfx::{Instance, InstanceKey, MeshHandle, RenderBackend};
use blackbox_vehicle::{GroundHit, SurfaceGrip, Vehicle};
use game_install::GameDir;
use glam::{Mat3, Mat4, Quat, Vec3};
use nfsmw_data::car::{Corner, WheelPose};
use nfsmw_data::world::{SectionData, WorldIndex, load_section};
use nfsmw_sim::InputState;

use crate::loader::LoadedModel;

/// Model wheel corner (0 front left, 1 front right, 2 rear right, 3 rear left) of each
/// library wheel index (0 front left, 1 front right, 2 rear left, 3 rear right).
const CORNER_OF_WHEEL: [usize; 4] = [0, 1, 3, 2];
/// The largest roll a wheel is drawn to make in one physics step (17 degrees).
const ROLL_CAP: f32 = 17.0 * std::f32::consts::PI / 180.0;

/// One drawn part of the car: its corner and whether it is the brake (steers, doesn't spin).
#[derive(Debug, Clone, Copy)]
struct CarPart {
    corner: usize,
    brake: bool,
}

/// The vehicle world's ground: the resident sections' collision packs (the game's own
/// road surfaces, barriers and steep faces), ray-cast through `CollisionWorld` — the same
/// path the full game drives on (scenes/world/drive/ground.rs).
pub struct SimGround {
    pub collision: blackbox_collision::CollisionWorld,
    pub surfaces: nfsmw_data::car::physics::SurfaceTable,
}

impl SimGround {
    /// A ground with no collision: the car falls to its spawn height and stays.
    pub fn empty() -> Self {
        Self {
            collision: blackbox_collision::CollisionWorld::new(None),
            surfaces: nfsmw_data::car::physics::SurfaceTable::default(),
        }
    }

    /// The road surface's y at a physics-space (x, z): a ray straight down from above the
    /// spawn onto the loaded packs, floor faces only (the game's own placement ray).
    pub fn road_y(&self, x: f32, z: f32, from_y: f32) -> Option<f32> {
        let options = blackbox_collision::RayOptions {
            barriers: false,
            skip_groups: true,
            exclude: u32::from(blackbox_collision::SURFACE_NO_GROUND) | u32::from(blackbox_collision::GROUP_EXCLUSION),
            ..blackbox_collision::RayOptions::default()
        };
        let hit = self.collision.ray_cast([x, from_y, z], [x, from_y - 200.0, z], &options)?;
        Some(hit.point[1])
    }
}

impl SimGround {
    /// The first wall (a barrier or a steep face, never the floor) between two physics-space
    /// points: the body's wall probe (scenes/world/drive/walls.rs's world_cast_with_mask).
    fn wall_probe(&self, from: Vec3, to: Vec3) -> Option<(Vec3, Vec3)> {
        let options = blackbox_collision::RayOptions {
            exclude: u32::from(blackbox_collision::GROUP_EXCLUSION),
            skip_groups: true,
            ..blackbox_collision::RayOptions::default()
        };
        let hit = self.collision.ray_cast(from.to_array(), to.to_array(), &options);
        // Rear-facing one-way barriers pass.
        let pack_hit = hit.filter(|h| {
            !(h.kind == blackbox_collision::HitKind::Barrier
                && h.surface_flags & blackbox_collision::BARRIER_TWO_SIDED == 0
                && !h.front_facing)
        });
        pack_hit.map(|h| (Vec3::from(h.point), Vec3::from(h.normal)))
    }
}

/// A centre that crossed a wall since the last step: the segment from `previous` to `position`
/// hits a wall whose face opposes the motion.
fn sweep_contact(ground: &SimGround, previous: Vec3, position: Vec3) -> Option<(Vec3, Vec3)> {
    let dir = position - previous;
    let len = dir.length();
    if len < 1e-4 {
        return None;
    }
    let options = blackbox_collision::RayOptions {
        exclude: u32::from(blackbox_collision::GROUP_EXCLUSION),
        skip_groups: true,
        ..blackbox_collision::RayOptions::default()
    };
    let hit = ground.collision.ray_cast(previous.to_array(), position.to_array(), &options)?;
    let normal = Vec3::from(hit.normal);
    // Only a face opposing the motion is a wall the centre crossed.
    (normal.dot(-dir) / len > 0.3).then(|| (Vec3::from(hit.point), normal))
}

impl blackbox_vehicle::Ground for SimGround {
    fn surface_grip(&self, tag: u32) -> SurfaceGrip {
        self.surfaces.grip(tag)
    }

    fn body_friction(&self, surface: u32) -> f32 {
        self.surfaces.body_friction(surface)
    }

    fn world_friction(&self, surface: u32) -> f32 {
        self.surfaces.world_friction(surface)
    }

    fn hit(&self, origin: Vec3, dir: Vec3, max_distance: f32) -> Option<GroundHit> {
        let end = origin + dir * max_distance;
        let options = blackbox_collision::RayOptions {
            barriers: false,
            skip_groups: true,
            exclude: u32::from(blackbox_collision::SURFACE_NO_GROUND) | u32::from(blackbox_collision::GROUP_EXCLUSION),
            ..blackbox_collision::RayOptions::default()
        };
        let hit = self.collision.ray_cast(origin.to_array(), end.to_array(), &options)?;
        Some(GroundHit {
            distance: hit.t * max_distance,
            normal: Vec3::from(hit.normal),
            surface: self.surfaces.grip(hit.surface_hash),
        })
    }
}

/// The physically simulated player car (`blackbox_vehicle::Vehicle`) over the heightfield.
pub struct DriveState {
    pub car: Vehicle,
    /// How the body reacts to walls (the pvehicle's walls record).
    wall_spec: nfsmw_data::car::physics::WallSpec,
    /// Real time not yet simulated, so the fixed step tracks the frame rate.
    pending_time: f32,
    /// The road height under the car when it spawned; the physics owns the height after that.
    spawn_z: f32,
    /// The assembled car model's instances, re-based onto the physics body each frame.
    pub body: Vec<Instance>,
    /// The corner and brake flag of each body instance, `None` for the body panels.
    parts: Vec<Option<CarPart>>,
    /// The wheel and brake mounts, when the assembly has the ecar wheel record.
    rigs: Option<[Corner; 4]>,
    /// The car's floor lift, applied to posed wheel transforms.
    lift: Mat4,
    /// The body centre's offset from the car model's origin (physics axes), so the
    /// model sits on the road under the centre of mass instead of floating above it.
    pivot: Vec3,
    /// Drawn roll angle of each corner (radians, within one turn).
    spin: [f32; 4],
}

impl DriveState {
    pub fn new(
        model: &LoadedModel,
        spec: blackbox_vehicle::VehicleSpec,
        walls: nfsmw_data::car::physics::WallSpec,
        pivot: Vec3,
        spawn: [f32; 3],
        yaw: f32,
        ground: &SimGround,
        ground_z: f32,
    ) -> Self {
        let mut car = Vehicle::new(spec);
        // Place via the world ray cast: (x, z) on the physics ground plane, the ray from
        // above the road down.
        let placed = car.place_on_ground(ground, spawn[0], spawn[2], spawn[1] + 3.0, yaw);
        if !placed {
            crate::log!("[NFSMW-VITA] ground placement failed, dropping onto the plane");
            car.place(Vec3::new(spawn[0], spawn[1] + 1.0, spawn[2]), Quat::IDENTITY);
        }
        // Which instances are the wheels: the assembly labels them by corner.
        let parts = model
            .corners
            .iter()
            .zip(&model.brakes)
            .map(|(corner, &brake)| corner.map(|corner| CarPart { corner, brake }))
            .collect();
        Self {
            car,
            wall_spec: walls,
            pending_time: 0.0,
            spawn_z: ground_z,
            body: model.instances.clone(),
            parts,
            rigs: model.corner_rigs,
            lift: model.lift,
            pivot,
            spin: [0.0; 4],
        }
    }

    /// Fixed 60 Hz physics steps from the pad, then the body's wall probes against the
    /// collision packs (scenes/world/drive/walls.rs's resolve, minus props and telemetry).
    /// `frame_seconds` accumulates: one physics step per 1/60 s of real time, whatever the
    /// frame rate (a 30 FPS frame runs two).
    pub fn step(&mut self, input: &InputState, ground: &SimGround, frame_seconds: f32) {
        self.pending_time += frame_seconds;
        while self.pending_time >= blackbox_vehicle::FIXED_STEP {
            self.pending_time -= blackbox_vehicle::FIXED_STEP;
            let previous = self.car.body().position;
            self.car.step(blackbox_vehicle::FIXED_STEP, input, ground);
            self.resolve_walls(previous, ground);
            for (corner, &wheel) in CORNER_OF_WHEEL.iter().enumerate() {
                let rate = self.car.wheel(wheel).angular_velocity;
                let delta = (rate * blackbox_vehicle::FIXED_STEP).clamp(-ROLL_CAP, ROLL_CAP);
                let next = self.spin[corner] + delta;
                self.spin[corner] = if next.is_finite() { next % std::f32::consts::TAU } else { 0.0 };
            }
        }
    }

    /// The body's mid-height probes against the packs: every one that sticks into a wall is
    /// pushed out and reacts through the rigid body's impulse routine.
    fn resolve_walls(&mut self, previous: Vec3, ground: &SimGround) {
        const FLOOR_NORMAL: f32 = 0.7;
        const MAX_DEPTH: f32 = 1.5;
        let body = self.car.body();
        let half = body.dimension() + body.spec().collision_box_pad;
        let (position, rot) = (body.position, body.rotation());
        let walls = &self.wall_spec;
        // The probes of the body's mid-height outline, cast from the centre outwards.
        let probes = [
            Vec3::new(half.x, 0.0, half.z),
            Vec3::new(-half.x, 0.0, half.z),
            Vec3::new(half.x, 0.0, -half.z),
            Vec3::new(-half.x, 0.0, -half.z),
            Vec3::new(0.0, 0.0, half.z),
            Vec3::new(0.0, 0.0, -half.z),
            Vec3::new(half.x, 0.0, 0.0),
            Vec3::new(-half.x, 0.0, 0.0),
        ];
        // A centre that crossed a wall since the last step goes back before the probes run,
        // or they would push the car on through.
        if let Some(hit) = sweep_contact(ground, previous, position) {
            let depth = (hit.0 - position).dot(hit.1);
            if depth > 0.0 {
                let plane = blackbox_vehicle::rigid_body::PlaneContact {
                    point: hit.0,
                    normal: hit.1,
                    friction_static: walls.friction[0],
                    friction_kinetic: walls.friction[1].min(walls.friction[0]),
                };
                let params =
                    blackbox_vehicle::rigid_body::ContactParams { restitution: 0.0, inertia_scale: walls.moment_scale };
                let _ = self.car.body_mut().react_plane_at(&plane, &params, None);
                return;
            }
        }
        // Collect every probing hit, resolve only the deepest: reacting to several probes
        // at once sums their angular impulses and spins the car.
        let mut deepest: Option<(Vec3, Vec3, f32)> = None;
        for &local in &probes {
            let probe = position + rot * local;
            let Some(hit) = ground.wall_probe(position, probe) else { continue };
            // Floor faces belong to the wheel handling.
            if hit.1.y.abs() > FLOOR_NORMAL {
                continue;
            }
            let depth = (hit.0 - probe).dot(hit.1);
            if depth <= 1e-4 || depth >= MAX_DEPTH {
                continue;
            }
            deepest = match deepest {
                Some((_, _, d)) if d >= depth => deepest,
                _ => Some((hit.0, hit.1, depth)),
            };
        }
        let Some((point, normal, _depth)) = deepest else { return };
        // The game's wall reaction: the contact acts at the centre on the body's mid height,
        // and a head-on hit damps the yaw spin instead of feeding it.
        let cog = self.car.body().world_cog();
        let centre = Vec3::new(cog.x, position.y, cog.z);
        let nose = -normal.dot(rot.z_axis);
        let closing = (-normal.dot(self.car.body().linear_velocity) / 5.0).clamp(0.0, 1.0);
        let damp = ((nose + 1.0) / 2.0).clamp(0.0, 1.0);
        let e = Vec3::new(normal.dot(rot.x_axis), normal.dot(rot.y_axis), normal.dot(rot.z_axis)) * walls.elasticity;
        let mut params =
            blackbox_vehicle::rigid_body::ContactParams { restitution: e.length(), inertia_scale: walls.moment_scale };
        params.restitution = 0.0;
        params.inertia_scale.y *= 1.0 + closing * damp * 8.0;
        let plane = blackbox_vehicle::rigid_body::PlaneContact {
            point,
            normal,
            friction_static: walls.friction[0],
            friction_kinetic: walls.friction[1].min(walls.friction[0]),
        };
        let _ = self.car.body_mut().react_plane_at(&plane, &params, Some(centre));
    }

    /// The posed instances for a frame: the body in world space, the wheels and brakes
    /// steered and rolled through the assembly's corner rigs (the library steers + = right,
    /// the model + = left).
    pub fn posed(&self) -> Vec<Instance> {
        let car_transform = self.transform();
        let angles = self.car.wheel_angles();
        let steer = [-angles.left, -angles.right, 0.0, 0.0];
        let mut out = Vec::with_capacity(self.body.len());
        for (inst, part) in self.body.iter().zip(&self.parts) {
            let mut posed = *inst;
            let local = match (part, &self.rigs) {
                (Some(part), Some(rigs)) => {
                    let pose = WheelPose { steer: steer[part.corner], spin: self.spin[part.corner], travel: 0.0 };
                    let (wheel, brake) = rigs[part.corner].posed(pose);
                    self.lift * if part.brake { brake } else { wheel }
                }
                _ => inst.transform,
            };
            posed.transform = car_transform * local;
            out.push(posed);
        }
        out
    }

    /// The car body's transform in render space. The physics space is x right, y up, z forward;
    /// the render world swaps the last two: a physics vector (x, y, z) is (x, z, y) in the world.
    /// The car model faces +x, its +y is left and +z up.
    pub fn transform(&self) -> Mat4 {
        let p = self.car.position();
        let rot = self.car.orientation();
        // The physics body sits at the collision box's centre; the model's origin is the
        // point on the road below it (scenes/world/drive/sim/mod.rs's model_origin).
        let origin = p - rot * self.pivot;
        // bConvertToBond: render (x, y, z) -> physics (-y, z, x); the inverse maps a physics
        // vector (px, py, pz) to render (pz, -px, py).
        let to_world = |v: Vec3| Vec3::new(v.z, -v.x, v.y);
        let world_forward = to_world(rot * Vec3::Z);
        let world_right = to_world(rot * Vec3::X);
        let world_up = to_world(rot * Vec3::Y);
        let basis = Mat3::from_cols(world_forward, -world_right, world_up);
        Mat4::from_translation(to_world(origin) - Vec3::Z * 0.09) * Mat4::from_mat3(basis)
    }
}

/// Chase camera: behind the car, looking at it.
/// The chase camera: behind the car at `distance`, `height` above it, with the right
/// stick's free-look orbit (`yaw`, `pitch`) around the car applied on top — the orbit
/// target stays the car, so looking around keeps it in frame.
pub fn chase_view(car: &Vehicle, distance: f32, height: f32, yaw: f32, pitch: f32) -> (Vec3, Vec3) {
    let p = car.position();
    let rot = car.orientation();
    let to_world = |v: Vec3| Vec3::new(v.z, -v.x, v.y);
    let forward = to_world(rot * Vec3::Z);
    let at = to_world(p) + Vec3::Z;
    let heading = f32::atan2(forward.y, forward.x) + yaw;
    let radius = distance * pitch.cos();
    let eye =
        Vec3::new(at.x - heading.cos() * radius, at.y - heading.sin() * radius, at.z + height + distance * pitch.sin());
    (eye, at)
}
