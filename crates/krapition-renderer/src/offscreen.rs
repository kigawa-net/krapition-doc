//! オフスクリーン描画（画面なしでフレームを書き出す）。
//!
//! GPU があれば Vulkan など何でも使える（X11 / WSI に依存しない）。
//! KRAPITION_CAPTURE を指定した viewer が、このモジュールでレンダリングして
//! BGRA 生データを書き出し、ffmpeg の rawvideo で mp4 にする。

use wgpu::TextureView;

use super::gpu::{
    EguiFrame, GpuError, LIGHT_DIR, MeshGpu, SHADER, depth_enabled, depth_state, fog_uniforms,
    make_depth_view,
};
use super::instances::Instance;
use super::mesh::{MeshInstance, MeshSet};

pub struct OffscreenRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    mesh: MeshGpu,
    depth_view: wgpu::TextureView,
    quad_vb: wgpu::Buffer,
    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    instance_buf: wgpu::Buffer,
    instance_cap: usize,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    adapter_name: String,
    egui_renderer: egui_wgpu::Renderer,
    /// リアル照明 + フォグ + 頂点色を使う（set_realistic）
    realistic: bool,
}

impl OffscreenRenderer {
    /// 指定サイズのオフスクリーンレンダラを作る。アダプタは surface なしで選ぶので
    /// ヘッドレスでも動く（GPU があれば GPU を使う）。
    pub async fn new(width: u32, height: u32) -> Result<Self, GpuError> {
        // WGPU_BACKEND=vulkan|gl でバックエンドを強制できる（既定は全候補から最良を選ぶ）
        let backends = match std::env::var("WGPU_BACKEND").as_deref() {
            Ok("gl") => wgpu::Backends::GL,
            Ok("vulkan") => wgpu::Backends::VULKAN,
            _ => wgpu::Backends::all(),
        };
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(GpuError::NoAdapter)?;
        // どのバックエンド/GPU を使ったかを必ず見えるようにする（撮影ログ用）
        let info = adapter.get_info();
        println!(
            "adapter: {} / backend {:?} / device {:?}",
            info.name, info.backend, info.device
        );
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("krapition-offscreen-device"),
                    ..Default::default()
                },
                None,
            )
            .await
            .map_err(GpuError::Device)?;

        // 表面と同じ見た目にするため sRGB を使う
        let format = wgpu::TextureFormat::Bgra8UnormSrgb;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("krapition-instances"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(SHADER)),
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera-uniform"),
            size: std::mem::size_of::<super::gpu::Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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
            label: Some("krapition-offscreen-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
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
            label: Some("krapition-offscreen-pipeline"),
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
                        attributes: &wgpu::vertex_attr_array![1 => Float32x4, 2 => Float32x4],
                    },
                ],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    // KRAPITION_GLOW=1 で加算ブレンド（発光風）。既定は REPLACE。
                    blend: Some(
                        if std::env::var("KRAPITION_GLOW").map(|v| v == "1").unwrap_or(false) {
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
                        },
                    ),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: depth_state(),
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

        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);
        let depth_view = make_depth_view(&device, width, height);
        let mesh = MeshGpu::new(&device, format, &bgl);

        Ok(Self {
            device,
            queue,
            pipeline,
            mesh,
            depth_view,
            quad_vb,
            uniform_buf,
            uniform_bg,
            instance_buf,
            instance_cap,
            format,
            width,
            height,
            adapter_name,
            egui_renderer,
            realistic: false,
        })
    }

    /// 使った GPU の名前（撮影オーバーレイ表示用）。
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// リアル照明・フォグを有効にする（既定 false = 既存シーンの見た目を維持）。
    pub fn set_realistic(&mut self, on: bool) {
        self.realistic = on;
    }

    /// 3D メッシュ（OBJ セット）をアップロードする。呼ぶまでメッシュは描画されない。
    pub fn upload_meshes(&mut self, set: &MeshSet) {
        self.mesh.upload(&self.device, &self.queue, set);
    }

    /// 1 フレーム描画して BGRA 生データを返す（ffmpeg の rawvideo で読める）。
    pub fn render(
        &mut self,
        vp: [[f32; 4]; 4],
        cam_right: [f32; 3],
        cam_up: [f32; 3],
        instances: &[Instance],
        meshes: &[Vec<MeshInstance>],
        egui: Option<EguiFrame<'_>>,
    ) -> Result<Vec<u8>, GpuError> {
        if instances.len() > self.instance_cap {
            self.instance_cap = instances.len().next_power_of_two();
            self.instance_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instances"),
                size: (self.instance_cap * std::mem::size_of::<Instance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        let (fog, fog_col) = fog_uniforms(self.realistic);
        let uniforms = super::gpu::Uniforms {
            vp,
            cam_right: [cam_right[0], cam_right[1], cam_right[2], 0.0],
            cam_up: [cam_up[0], cam_up[1], cam_up[2], 0.0],
            light: [LIGHT_DIR[0], LIGHT_DIR[1], LIGHT_DIR[2], 0.0],
            fog,
            fog_col,
        };
        self.queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        if !instances.is_empty() {
            self.queue
                .write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(instances));
        }
        self.mesh.prepare(&self.device, &self.queue, meshes);

        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen-color"),
            size: wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view: TextureView = tex.create_view(&wgpu::TextureViewDescriptor::default());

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
            let depth_attachment = if depth_enabled() {
                Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                })
            } else {
                None
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("krapition-offscreen-pass"),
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
                depth_stencil_attachment: depth_attachment,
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
            self.mesh.draw(&mut pass);
        }
        // egui は深度ステートを持たないので独立パス
        if let Some(egui) = &egui {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("krapition-offscreen-egui-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut egui_pass = pass.forget_lifetime();
            self.egui_renderer.render(&mut egui_pass, egui.jobs, &egui.screen);
        }

        // 読み戻し（1280x720x4 は 256 の倍数なので行パディングは発生しない）
        let bytes_per_row = self.width * 4;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen-readback"),
            size: (bytes_per_row * self.height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &out_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));
        if let Some(egui) = &egui {
            for id in &egui.textures_delta.free {
                self.egui_renderer.free_texture(id);
            }
        }
        let (sender, rx) = std::sync::mpsc::channel();
        out_buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().expect("map result").map_err(GpuError::Readback)?;
        let data = out_buf.slice(..).get_mapped_range().to_vec();
        out_buf.unmap();
        Ok(data)
    }
}
