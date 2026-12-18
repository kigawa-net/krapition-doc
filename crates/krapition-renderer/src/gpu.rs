//! Minimal wgpu backend: window surface + instanced quads.
//!
//! Not exercised headlessly. The viewer binary (`apps/krapition-viewer`)
//! owns the event loop; this module owns GPU resources.

use std::sync::Arc;

use crate::Instance;

pub(crate) const SHADER: &str = r#"
struct Uniforms {
    vp: mat4x4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsIn {
    @location(0) corner: vec2<f32>,
    @location(1) ipos: vec4<f32>,
    @location(2) icol: vec4<f32>,
};
struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs(in: VsIn) -> VsOut {
    let world = in.ipos.xyz
        + (u.cam_right.xyz * in.corner.x + u.cam_up.xyz * in.corner.y) * in.ipos.w;
    var out: VsOut;
    out.clip = u.vp * vec4<f32>(world, 1.0);
    out.color = in.icol.rgb;
    return out;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
"#;

/// 112 bytes: view-proj (64) + camera right (16) + camera up (16) + pad (16).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Uniforms {
    pub vp: [[f32; 4]; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub _pad: [f32; 4],
}

#[derive(Debug)]
pub enum GpuError {
    NoAdapter,
    NoSurface,
    Device(wgpu::RequestDeviceError),
    Surface(wgpu::CreateSurfaceError),
    Readback(wgpu::BufferAsyncError),
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuError::NoAdapter => write!(f, "no suitable GPU adapter"),
            GpuError::NoSurface => write!(f, "surface not configured"),
            GpuError::Device(e) => write!(f, "device request failed: {e}"),
            GpuError::Surface(e) => write!(f, "surface creation failed: {e}"),
            GpuError::Readback(e) => write!(f, "readback failed: {e}"),
        }
    }
}

impl std::error::Error for GpuError {}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    quad_vb: wgpu::Buffer,
    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    instance_buf: wgpu::Buffer,
    instance_cap: usize,
    egui_renderer: egui_wgpu::Renderer,
}

/// Paint jobs for one egui frame, produced by the viewer.
pub struct EguiFrame<'a> {
    pub jobs: &'a [egui::ClippedPrimitive],
    pub textures_delta: &'a egui::TexturesDelta,
    pub screen: egui_wgpu::ScreenDescriptor,
}

impl Renderer {
    /// Egui paint entry point (viewer drives input via egui-winit).
    pub fn egui_context() -> egui::Context {
        let ctx = egui::Context::default();
        // 日本語フォールバック（システムの Noto Sans CJK があれば使う。無ければ豆腐になる）
        for p in [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/home/kigawa/dev/tools/fonts/NotoSansCJK-Regular.ttc",
        ] {
            if let Ok(data) = std::fs::read(p) {
                let mut fonts = egui::FontDefinitions::default();
                fonts.font_data.insert(
                    "noto_cjk".into(),
                    std::sync::Arc::new(egui::FontData::from_owned(data)),
                );
                for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                    if let Some(list) = fonts.families.get_mut(&fam) {
                        list.push("noto_cjk".into());
                    }
                }
                ctx.set_fonts(fonts);
                break;
            }
        }
        ctx
    }    pub async fn new(window: Arc<winit::window::Window>) -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let surface = instance
            .create_surface(window.clone())
            .map_err(GpuError::Surface)?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or(GpuError::NoAdapter)?;
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("krapition-device"),
                    ..Default::default()
                },
                None,
            )
            .await
            .map_err(GpuError::Device)?;

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("krapition-instances"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(SHADER)),
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera-uniform"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("krapition-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        // Quad corners for two triangles.
        let quad: [[f32; 2]; 6] = [
            [-0.5, -0.5],
            [0.5, -0.5],
            [0.5, 0.5],
            [-0.5, -0.5],
            [0.5, 0.5],
            [-0.5, 0.5],
        ];
        let quad_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quad"),
            size: (quad.len() * 8) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&quad_vb, 0, bytemuck::cast_slice(&quad));
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("krapition-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                buffers: &[
                    wgpu::VertexBufferLayout {
                        array_stride: 8,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x2],
                    },
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Instance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![
                            1 => Float32x4,
                            2 => Float32x4
                        ],
                    },
                ],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    // KRAPITION_GLOW=1 で加算ブレンド（発光風）。既定は REPLACE。
                    blend: Some(if std::env::var("KRAPITION_GLOW").map(|v| v == "1").unwrap_or(false) {
                        wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }
                    } else {
                        wgpu::BlendState::REPLACE
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let instance_cap = 4096;
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instances"),
            size: (instance_cap * std::mem::size_of::<Instance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let egui_renderer = egui_wgpu::Renderer::new(&device, config.format, None, 1, false);

        Ok(Self {
            device,
            queue,
            surface,
            config,
            pipeline,
            quad_vb,
            uniform_buf,
            uniform_bg,
            instance_buf,
            instance_cap,
            egui_renderer,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.config.width = width.max(1);
        self.config.height = height.max(1);
        self.surface.configure(&self.device, &self.config);
    }

    /// Upload uniforms + instances and draw. `egui` overlays the UI pass
    /// when present (textures deltas applied first, per egui-wgpu flow).
    pub fn render(
        &mut self,
        vp: [[f32; 4]; 4],
        cam_right: [f32; 3],
        cam_up: [f32; 3],
        instances: &[Instance],
        egui: Option<EguiFrame<'_>>,
    ) -> Result<(), GpuError> {
        if instances.len() > self.instance_cap {
            self.instance_cap = instances.len().next_power_of_two();
            self.instance_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instances"),
                size: (self.instance_cap * std::mem::size_of::<Instance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        let uniforms = Uniforms {
            vp,
            cam_right: [cam_right[0], cam_right[1], cam_right[2], 0.0],
            cam_up: [cam_up[0], cam_up[1], cam_up[2], 0.0],
            _pad: [0.0; 4],
        };
        self.queue.write_buffer(
            &self.uniform_buf,
            0,
            bytemuck::bytes_of(&uniforms),
        );
        // 0 件のフレーム（初期化直後など）で write_buffer が panic するためガードする
        if !instances.is_empty() {
            self.queue.write_buffer(
                &self.instance_buf,
                0,
                bytemuck::cast_slice(instances),
            );
        }

        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.config);
                return Ok(());
            }
            Err(_) => return Err(GpuError::NoSurface),
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // Egui texture maintenance + buffer upload before encoding passes.
        if let Some(egui) = &egui {
            for (id, delta) in &egui.textures_delta.set {
                self.egui_renderer.update_texture(&self.device, &self.queue, *id, delta);
            }
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        if let Some(egui) = &egui {
            let _ = self.egui_renderer.update_buffers(
                &self.device,
                &self.queue,
                &mut encoder,
                egui.jobs,
                &egui.screen,
            );
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("krapition-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.02,
                            g: 0.03,
                            b: 0.05,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.uniform_bg, &[]);
            pass.set_vertex_buffer(0, self.quad_vb.slice(..));
            if !instances.is_empty() {
                pass.set_vertex_buffer(
                    1,
                    self.instance_buf
                        .slice(..std::mem::size_of_val(instances) as u64),
                );
                pass.draw(0..6, 0..instances.len() as u32);
            }
            if let Some(egui) = &egui {
                let mut egui_pass = pass.forget_lifetime();
                self.egui_renderer.render(&mut egui_pass, egui.jobs, &egui.screen);
            }
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present();
        if let Some(egui) = &egui {
            for id in &egui.textures_delta.free {
                self.egui_renderer.free_texture(id);
            }
        }
        Ok(())
    }
}
