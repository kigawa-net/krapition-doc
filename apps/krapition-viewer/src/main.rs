//! Phase-1 demo viewer: particle world + event-driven physics + wgpu view.
//!
//! Requires a GPU + display to run. Headless CI only compile-checks this
//! binary (`cargo check -p krapition-viewer`).

use std::sync::Arc;
use std::time::Instant;

use glam::Vec3;
use krapition_generator::{ParticleSpec, generate_particles, populate};
use krapition_physics::{Chunk, detect_collisions, resolve_contacts};
use krapition_renderer::{Camera, gpu::Renderer, pack_instances};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

const ENTITY_COUNT: usize = 20_000;
const SIM_SLICE: f64 = 1.0 / 60.0;

struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    chunk: Option<Chunk>,
    camera: Camera,
    sim_time: f64,
    last_frame: Instant,
    frames: u64,
}

impl App {
    fn new() -> Self {
        Self {
            window: None,
            renderer: None,
            chunk: None,
            camera: Camera {
                eye: Vec3::new(0.0, 40.0, 120.0),
                target: Vec3::new(0.0, 20.0, 0.0),
                up: Vec3::Y,
                fov_y_rad: 1.0,
                aspect: 16.0 / 9.0,
                near: 0.1,
                far: 1000.0,
            },
            sim_time: 0.0,
            last_frame: Instant::now(),
            frames: 0,
        }
    }

    fn redraw(&mut self) {
        let (Some(window), Some(renderer), Some(chunk)) =
            (&self.window, &mut self.renderer, &mut self.chunk)
        else {
            return;
        };
        // Advance the world one fixed slice per frame (Phase-1 demo pacing;
        // the chunk itself stays event-driven under the hood).
        self.sim_time += SIM_SLICE;
        if chunk.step_until(self.sim_time).is_err() {
            return;
        }
        let contacts = detect_collisions(chunk.world(), 2.0);
        resolve_contacts(chunk.world_mut(), &contacts);

        let vp = self.camera.view_proj();
        let instances = pack_instances(chunk.world(), &self.camera, 20_000);
        // Camera basis for billboarding.
        let fwd = (self.camera.target - self.camera.eye).normalize();
        let right = fwd.cross(self.camera.up).normalize();
        let up = right.cross(fwd).normalize();
        let cols = vp.to_cols_array_2d();
        if renderer
            .render(cols, right.to_array(), up.to_array(), &instances)
            .is_err()
        {
            return;
        }
        self.frames += 1;
        let elapsed = self.last_frame.elapsed().as_secs_f64();
        if elapsed >= 1.0 {
            window.set_title(&format!(
                "krapition viewer | {} entities | {} contacts | {:.0} fps",
                chunk.world().alive_count(),
                contacts.len(),
                self.frames as f64 / elapsed
            ));
            self.frames = 0;
            self.last_frame = Instant::now();
        }
        window.request_redraw();
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes().with_title("krapition viewer"))
                .expect("window"),
        );
        let size = window.inner_size();
        self.camera.aspect = size.width as f32 / size.height.max(1) as f32;
        let renderer =
            pollster::block_on(Renderer::new(window.clone())).expect("gpu renderer");
        self.window = Some(window);
        self.renderer = Some(renderer);

        let mut world = krapition_ecs::World::new();
        populate(
            &mut world,
            &generate_particles(
                0xC0F6_EE42_5EED_0001,
                &ParticleSpec {
                    count: ENTITY_COUNT,
                    bounds: ([-60.0, 0.0, -60.0], [60.0, 80.0, 60.0]),
                    speed: (0.0, 6.0),
                    radius: 0.5,
                    mass: 1.0,
                    restitution: 0.4,
                },
            ),
        );
        self.chunk = Some(Chunk::new(world, [0.0, -9.81, 0.0]));
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(r) = &mut self.renderer {
                    r.resize(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => self.redraw(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new();
    event_loop.run_app(&mut app)?;
    Ok(())
}
