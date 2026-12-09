//! Phase-5 demo viewer: particles + event-driven physics + wgpu view +
//! egui overlay (metrics, display modes).
//!
//! Requires a GPU + display to run. Headless CI only compile-checks this
//! binary (`cargo check -p krapition-viewer`).

use std::sync::Arc;
use std::time::Instant;

use glam::Vec3;
use krapition_generator::{ParticleSpec, generate_particles, populate};
use krapition_metrics::Registry;
use krapition_physics::{Chunk, detect_collisions, resolve_contacts};
use krapition_renderer::{Camera, Instance, gpu::EguiFrame, gpu::Renderer, pack_instances};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

const ENTITY_COUNT: usize = 20_000;
const SIM_SLICE: f64 = 1.0 / 60.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DisplayMode {
    Speed,
    Uniform,
    Depth,
}

impl DisplayMode {
    fn all() -> [DisplayMode; 3] {
        [DisplayMode::Speed, DisplayMode::Uniform, DisplayMode::Depth]
    }
    fn name(&self) -> &'static str {
        match self {
            DisplayMode::Speed => "Speed",
            DisplayMode::Uniform => "Uniform",
            DisplayMode::Depth => "Depth",
        }
    }
}

fn colorize(instances: &mut [Instance], mode: DisplayMode, eye: Vec3, far: f32) {
    match mode {
        DisplayMode::Speed => {}
        DisplayMode::Uniform => {
            for inst in instances.iter_mut() {
                inst.color = [0.85, 0.87, 0.9];
            }
        }
        DisplayMode::Depth => {
            for inst in instances.iter_mut() {
                let d = Vec3::new(inst.pos[0], inst.pos[1], inst.pos[2]).distance(eye);
                let t = (d / far).clamp(0.0, 1.0);
                inst.color = [t, t, 1.0 - 0.5 * t];
            }
        }
    }
}

struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    chunk: Option<Chunk>,
    camera: Camera,
    metrics: Registry,
    mode: DisplayMode,
    sim_time: f64,
    last_frame: Instant,
    frames: u64,
    last_fps: f64,
    last_contacts: usize,
    last_step_ms: f64,
}

impl App {
    fn new() -> Self {
        Self {
            window: None,
            renderer: None,
            egui_ctx: Renderer::egui_context(),
            egui_state: None,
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
            metrics: Registry::new(),
            mode: DisplayMode::Speed,
            sim_time: 0.0,
            last_frame: Instant::now(),
            frames: 0,
            last_fps: 0.0,
            last_contacts: 0,
            last_step_ms: 0.0,
        }
    }

    fn redraw(&mut self) {
        let (Some(window), Some(renderer), Some(chunk)) =
            (&self.window, &mut self.renderer, &mut self.chunk)
        else {
            return;
        };
        let step_start = Instant::now();
        self.sim_time += SIM_SLICE;
        if chunk.step_until(self.sim_time).is_err() {
            return;
        }
        let contacts = detect_collisions(chunk.world(), 2.0);
        resolve_contacts(chunk.world_mut(), &contacts);
        self.last_step_ms = step_start.elapsed().as_secs_f64() * 1000.0;
        self.last_contacts = contacts.len();
        self.metrics.counter("physics_steps", 1);
        self.metrics.counter("contacts_resolved", contacts.len() as u64);
        self.metrics.gauge("sim_time", self.sim_time);
        self.metrics.gauge("entities", chunk.world().alive_count() as f64);
        self.metrics.observe("step_seconds", step_start.elapsed().as_secs_f64());

        let vp = self.camera.view_proj();
        let mut instances = pack_instances(chunk.world(), &self.camera, 20_000);
        colorize(&mut instances, self.mode, self.camera.eye, self.camera.far);
        let fwd = (self.camera.target - self.camera.eye).normalize();
        let right = fwd.cross(self.camera.up).normalize();
        let up = right.cross(fwd).normalize();
        let cols = vp.to_cols_array_2d();

        // Egui frame (locals avoid borrow overlap with chunk/renderer).
        let mut mode = self.mode;
        let (fps, sim_time, step_ms, contacts, entities, instances_len) = (
            self.last_fps,
            self.sim_time,
            self.last_step_ms,
            self.last_contacts,
            chunk.world().alive_count(),
            instances.len(),
        );
        let egui_state = self.egui_state.as_mut().unwrap();
        let raw_input = egui_state.take_egui_input(window);
        let full_output = self.egui_ctx.run(raw_input, |ctx| {
            egui::Window::new("Krapition").show(ctx, |ui| {
                ui.label(format!("entities: {entities}"));
                ui.label(format!("fps: {fps:.0}"));
                ui.label(format!("sim time: {sim_time:.2}s"));
                ui.label(format!("step: {step_ms:.2} ms"));
                ui.label(format!("contacts: {contacts}"));
                ui.label(format!("instances: {instances_len}"));
                ui.separator();
                ui.label("Display mode:");
                for m in DisplayMode::all() {
                    ui.radio_value(&mut mode, m, m.name());
                }
            });
        });
        self.mode = mode;
        egui_state.handle_platform_output(window, full_output.platform_output);
        let ppp = window.scale_factor() as f32;
        let paint_jobs = self.egui_ctx.tessellate(full_output.shapes, ppp);
        let size = window.inner_size();
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [size.width, size.height],
            pixels_per_point: ppp,
        };
        let frame = EguiFrame {
            jobs: &paint_jobs,
            textures_delta: &full_output.textures_delta,
            screen,
        };
        if renderer
            .render(cols, right.to_array(), up.to_array(), &instances, Some(frame))
            .is_err()
        {
            return;
        }
        self.frames += 1;
        let elapsed = self.last_frame.elapsed().as_secs_f64();
        if elapsed >= 1.0 {
            self.last_fps = self.frames as f64 / elapsed;
            self.metrics.gauge("fps", self.last_fps);
            window.set_title(&format!(
                "krapition viewer | {} entities | {} contacts | {:.0} fps | {:?}",
                chunk.world().alive_count(),
                self.last_contacts,
                self.last_fps,
                self.mode,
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
        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        self.window = Some(window);
        self.renderer = Some(renderer);
        self.egui_state = Some(egui_state);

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
        if let Some(state) = &mut self.egui_state {
            if let Some(window) = &self.window {
                let resp = state.on_window_event(window, &event);
                // Let egui consume pointer/keyboard; window chrome stays ours.
                let _ = resp.consumed;
            }
        }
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
