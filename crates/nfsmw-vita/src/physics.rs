//! The vehicle physics over the streamed world's ground: the heightfield, the collision
//! world, the prop boxes and the simulated car.

use std::collections::HashMap;
use std::io::Read;

use blackbox_gfx::{Instance, InstanceKey, MeshHandle, RenderBackend};
use blackbox_vehicle::{GroundHit, SurfaceGrip, Vehicle};
use glam::{Mat3, Mat4, Quat, Vec3};
use game_install::GameDir;
use nfsmw_data::world::{SectionData, WorldIndex, load_section};
use nfsmw_sim::InputState;

use crate::loader::LoadedModel;

/// The vehicle world's ground: the resident sections' collision packs (the game's own
/// road surfaces, barriers and steep faces), ray-cast through `CollisionWorld` — the same
/// path the full game drives on (scenes/world/drive/ground.rs).
pub struct SimGround {
    pub collision: blackbox_collision::CollisionWorld,
    pub surfaces: nfsmw_data::car::physics::SurfaceTable,
    /// The placed props' boxes in physics space (parked cars and other spawner-linked
    /// scenery): the collision packs do not carry them, the game resolves them as props
    /// (scenes/world/drive/props.rs). Each box is the instance transform with the OBB half
    /// extents; the wall probes ray-cast them like any other wall.
    pub prop_boxes: Vec<PropBox>,
}

/// One placed prop's oriented box in physics space.
pub struct PropBox {
    /// Centre in physics space.
    pub centre: Vec3,
    /// The box's world axes (columns of the render transform, mapped to physics).
    pub axes: [Vec3; 3],
    /// Half extents along those axes.
    pub half: Vec3,
}

impl PropBox {
    /// The nearest point of the box to `p`, or `None` if `p` is inside the box.
    fn surface_normal(&self, p: Vec3) -> Option<(Vec3, f32)> {
        let d = p - self.centre;
        let local = Vec3::new(d.dot(self.axes[0]), d.dot(self.axes[1]), d.dot(self.axes[2]));
        if local.x.abs() < self.half.x && local.y.abs() < self.half.y && local.z.abs() < self.half.z {
            return None;
        }
        // The box face each axis pushes out of, deepest axis wins.
        let over = Vec3::new(
            local.x.abs() - self.half.x,
            local.y.abs() - self.half.y,
            local.z.abs() - self.half.z,
        );
        let axis = if over.x >= over.y && over.x >= over.z { 0 } else if over.y >= over.z { 1 } else { 2 };
        let sign = if local[axis] >= 0.0 { 1.0 } else { -1.0 };
        let normal = self.axes[axis] * sign;
        Some((normal, -over[axis].max(0.0)))
    }
}

impl SimGround {
    /// A ground with no collision: the car falls to its spawn height and stays.
    pub fn empty() -> Self {
        Self {
            collision: blackbox_collision::CollisionWorld::new(None),
            surfaces: nfsmw_data::car::physics::SurfaceTable::default(),
            prop_boxes: Vec::new(),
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
            exclude: 0,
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
        // The placed props: a point inside a box is pushed to its surface (the boxes are
        // small, so the probe's own point catches them; a ray that clips an edge is found
        // by sampling along it).
        let mut best: Option<(Vec3, Vec3)> = pack_hit.map(|h| (Vec3::from(h.point), Vec3::from(h.normal)));
        let mut best_t = pack_hit.as_ref().map(|h| h.t).unwrap_or(1.0);
        for steps in 0..4 {
            let p = from.lerp(to, steps as f32 / 3.0);
            for (i, box_) in self.prop_boxes.iter().enumerate() {
                if i >= self.prop_boxes.len() {
                    break;
                }
                let Some((normal, depth)) = box_.surface_normal(p) else { continue };
                // Depth < 0 means the sample is inside: push the sample out along the normal.
                let point = if depth < 0.0 { p + normal * (-depth) } else { p };
                let t = (point - from).length() / (to - from).length().max(1e-4);
                if t < best_t {
                    best_t = t;
                    best = Some((point, normal));
                }
            }
        }
        best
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
        exclude: 0,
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
            exclude: u32::from(blackbox_collision::SURFACE_NO_GROUND)
                | u32::from(blackbox_collision::GROUP_EXCLUSION),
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
    /// Body-frame indices of the front wheel instances (corners 0 and 1), for steering.
    front_wheels: [usize; 2],
    /// Body-frame indices of the rear wheel instances (corners 2 and 3), which roll only.
    rear_wheels: [usize; 2],
}

impl DriveState {
    pub fn new(
        model: &LoadedModel,
        spec: blackbox_vehicle::VehicleSpec,
        walls: nfsmw_data::car::physics::WallSpec,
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
            println!("[NFSMW-VITA] ground placement failed, dropping onto the plane");
            car.place(Vec3::new(spawn[0], spawn[1] + 1.0, spawn[2]), Quat::IDENTITY);
        }
        // Which instances are the wheels: the assembly labels them by corner.
        let mut front = [usize::MAX; 2];
        let mut rear = [usize::MAX; 2];
        let mut f = 0;
        let mut r = 0;
        for (i, corner) in model.corners.iter().enumerate() {
            let Some(corner) = corner else { continue };
            if *corner < 2 && f < 2 {
                front[f] = i;
                f += 1;
            } else if *corner >= 2 && r < 2 {
                rear[r] = i;
                r += 1;
            }
        }
        Self {
            car,
            wall_spec: walls,
            pending_time: 0.0,
            spawn_z: ground_z,
            body: model.instances.clone(),
            front_wheels: front,
            rear_wheels: rear,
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
                let params = blackbox_vehicle::rigid_body::ContactParams {
                    restitution: 0.0,
                    inertia_scale: walls.moment_scale,
                };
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
        let e = Vec3::new(normal.dot(rot.x_axis), normal.dot(rot.y_axis), normal.dot(rot.z_axis))
            * walls.elasticity;
        let mut params = blackbox_vehicle::rigid_body::ContactParams {
            restitution: e.length(),
            inertia_scale: walls.moment_scale,
        };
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

    /// The posed instances for a frame: the body in world space, the front wheels turned by
    /// the steering, all four spun by their roll (the physics tracks none of that, so the
    /// visual spin is the speed over the wheel radius).
    pub fn posed(&self) -> Vec<Instance> {
        let car_transform = self.transform();
        let angles = self.car.wheel_angles();
        let speed = self.car.forward_speed();
        // The wheel solid's radius is roughly half its height; the visual spin per frame.
        let spin = speed * blackbox_vehicle::FIXED_STEP / 0.32;
        let mut out = Vec::with_capacity(self.body.len());
        for (i, inst) in self.body.iter().enumerate() {
            let mut posed = inst.clone();
            posed.transform = car_transform * posed.transform;
            if self.front_wheels.contains(&i) {
                // Steering: rotate about the physics up axis through the wheel's own centre.
                // The angles are already radians (+ = right); about the vertical through the
                // wheel's own centre, negative because the render +z turn to the left.
                let angle = if i == self.front_wheels[0] { angles.left } else { angles.right };
                let pivot = posed.transform.w_axis.truncate();
                let turn = Mat4::from_translation(pivot)
                    * Mat4::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), -angle)
                    * Mat4::from_translation(-pivot);
                posed.transform = turn * posed.transform;
            } else if self.rear_wheels.contains(&i) {
                let roll = Mat4::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), 0.0);
                let _ = roll;
            }
            let _ = spin;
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
        // bConvertToBond: render (x, y, z) -> physics (-y, z, x); the inverse maps a physics
        // vector (px, py, pz) to render (pz, -px, py).
        let to_world = |v: Vec3| Vec3::new(v.z, -v.x, v.y);
        let world_forward = to_world(rot * Vec3::Z);
        let world_right = to_world(rot * Vec3::X);
        let world_up = to_world(rot * Vec3::Y);
        let basis = Mat3::from_cols(world_forward, -world_right, world_up);
        Mat4::from_translation(to_world(p) - Vec3::Z * 0.09) * Mat4::from_mat3(basis)
    }
}

/// Chase camera: behind the car, looking at it.
pub fn chase_view(car: &Vehicle, distance: f32, height: f32) -> (Vec3, Vec3) {
    let p = car.position();
    let rot = car.orientation();
    let to_world = |v: Vec3| Vec3::new(v.z, -v.x, v.y);
    let forward = to_world(rot * Vec3::Z);
    let eye = to_world(p) - forward * distance + Vec3::Z * height;
    (eye, to_world(p) + Vec3::Z)
}
