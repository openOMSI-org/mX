<!-- logo goes here -->

<h1 align="center">mX</h1>

<p align="center">
  A bindless graphics library in Rust for Metal 3, Vulkan and Direct3D 12,<br>
  with wgpu's API on top so that existing wgpu code runs on it unchanged.
</p>

<p align="center">
  <a href="https://github.com/openOMSI-org/mX/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/openOMSI-org/mX/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: AGPL-3.0-only" src="https://img.shields.io/badge/license-AGPL--3.0--only-f47f30"></a>
  <img alt="Rust 1.88+" src="https://img.shields.io/badge/rust-1.88%2B-2d3138?logo=rust&logoColor=white">
</p>

mX is the renderer backend of [openOMSI](https://github.com/openOMSI-org/openOMSI) and replaces
wgpu there. Every texture view, sampler and buffer view gets an index in a heap, and shaders
pick them by that index. A draw needs a pipeline and some bytes of immediates. There are no
bind group layouts and no bind groups per material.

Shaders stay in WGSL. mX compiles them with [naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga)
using the options wgpu uses, and its tests compare the result with wgpu pixel by pixel, so a
renderer that moves to mX draws the same picture.

> [!NOTE]
> mX is developed together with openOMSI, its first user. The API may still change.

## Example

```rust
let adapter = mx::Instance::new().default_adapter()?;
let (device, queue) = adapter.request_device(&Default::default())?;

let view = texture.create_view(&Default::default())?; // the view gets a heap index
pass.set_pipeline(&pipeline);
pass.set_immediates(0, bytemuck::cast_slice(&[view.index(), sampler.index()]));
pass.draw(0..3, 0..1);
```

```wgsl
struct Draw { tex: u32, smp: u32 }
var<immediate> draw: Draw;

@fragment
fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return textureSample(mx_tex2d[draw.tex], mx_samplers[draw.smp], uv);
}
```

[`crates/mx/examples/window.rs`](crates/mx/examples/window.rs) is a complete program that opens a
window and draws into it: `cargo run -p mx --example window`.

## Features

- A bindless heap that any WGSL shader reads through `mx_tex2d[i]`, `mx_samplers[j]` and the
  other prelude arrays. Bind groups 0 to 6 remain for uniforms, storage buffers and code that
  is being ported.
- Native Metal 3, Vulkan and Direct3D 12 backends, chosen at compile time with no dispatch
  layer between the API and the driver.
- `wgpu-mx`, an implementation of wgpu 29's API on mX. Point a `wgpu` dependency at it and a
  wgpu renderer builds and runs as it is; openOMSI's does.
- GPU-driven batches whose draw count the GPU writes: Metal indirect command buffers encoded by
  a kernel, Vulkan `vkCmdDrawIndexedIndirectCount`, Direct3D 12 `ExecuteIndirect`.
- Render and compute pipelines, MSAA, render bundles, indirect and multi-draw indirect draws,
  timestamp and occlusion queries, ray queries with acceleration structure refits, surfaces,
  and the native handles that MetalFX, DLSS, FSR 3 and OpenXR need.
- wgpu's guarantees: a new texture or buffer reads as zeros, queue writes land before the next
  submission, and no barriers are written by hand. mX writes narrow ones itself: per-command
  stage and access masks on Vulkan, enhanced barriers on Direct3D 12.
- Low CPU cost per pass: a residency set on macOS 15 and later, and staging rings for queue
  writes on every backend.

## Platforms

| Platform | Backend | State |
|----------|---------|-------|
| macOS 13+, iOS 16+ (supported GPU families) | Metal 3, native bindless with argument buffer tier 2 | Historically tested on physical Apple Silicon with wgpu pixel parity and Metal validation. Hosted CI may lack a usable Metal device. |
| Linux, Android; optional Windows/macOS | Vulkan 1.3, or 1.2 with dynamic rendering, synchronization2 and timeline semaphores; native Bindless additionally requires descriptor indexing | MoltenVK historically tested; Linux lavapipe conformance and wgpu parity passed in the preceding qualification revision. Android cross-build is not a physical-device test. Independent Standard device implementation added; qualification pending. |
| Windows | Direct3D 12, conventional tier 1 or native bindless tier 2+, supported shader compiler/model | WARP conformance and wgpu parity passed in the preceding qualification revision. Experimental independent Standard device admits tier 1; physical GPU and tier-1 runtime qualification pending. |
| Linux, Android, Windows through ANGLE | OpenGL ES 3.0+ / desktop OpenGL 3.3+ (`gl` feature), bound tier | Linux Mesa software conformance passed in the preceding qualification revision. Physical GPUs and Windows ANGLE are not qualified by those runs. |
| Older Windows GPUs | Direct3D 11 (feature level 11.0/11.1, D3D11.1 context), bound tier | Native DX11 WARP conformance passed in the preceding qualification revision; physical hardware still required. |
| Older Macs (Intel, AMD), A11–A13 | Metal 2, bound tier | Historically tested on an M4 forced to Metal 2 mode; older physical GPUs not established by that test. |
| No GPU (dedicated servers, tests) | Explicit no-op device with the `noop` feature | No rendering, no native bindless; never part of automatic graphics backend selection. |

The explicit device profile API is the experimental foundation of the mX 2.0
migration. Existing `request_device` callers retain their original behavior.

```rust
let (device, queue, effective) =
    adapter.request_device_with_profile(&descriptor, mx::BindingProfile::Standard)?;
```

Standard selects conventional bindings independently of native bindless
support. Bindless and Auto resolve to Standard if native heap capability
is absent; the effective profile is returned to the caller. Auto currently
uses capabilities, not performance measurements. Select the matching shader
and resource variants. DX12 Standard still uses ordinary descriptor tables
and descriptor heaps, as required by D3D12, but no native bindless arrays.
Vulkan Standard requires Vulkan 1.2/1.3 with the synchronization and rendering
features listed above. Native heap shaders are not portable to those
independent Standard devices; use ordinary bind groups instead.

For wgpu-shaped code, `wgpu_mx::Instance::new_standard` and
`wgpu_mx::custom::instance_standard` opt into this device path without
changing existing constructors. The compatibility facade is not a guarantee
of complete wgpu API parity. Standard implementations and hardware coverage
are still being qualified; do not interpret adapter enumeration or a
software-driver pass as proof of physical GPU compatibility.

Set `MX_GL_API=desktop` or `MX_GL_API=es` for a strict GL context choice;
the existing `MX_GL_DESKTOP` preference still permits fallback. CI uses
strict choices so an ES context cannot pass the desktop lane. See
[backend qualification](docs/BACKEND_QUALIFICATION.md) for the distinction
between software-renderer tests, cross-builds and physical GPU validation.

The `vulkan` feature selects the Vulkan backend on any platform, including macOS through
MoltenVK; the `gl` feature selects OpenGL, where the heap is kept on the CPU and shaders read
it through bindings filled at each draw. [docs/STATUS.md](docs/STATUS.md) lists what is tested and what is not.

## Performance

openOMSI on the Grundorf map with 30 AI vehicles, Enhanced graphics, MetalFX and 2x MSAA on an
Apple M4. Each build ran twice for 40 seconds, alternating with the other.

| | mX | wgpu |
|---|---|---|
| Frames per second | 104 | 82 |
| GPU time per frame, all passes | 6.8 ms | 8.0 ms |
| CPU time to record a frame | 1.35 ms | 1.9 ms |
| Frame time, p50 / p95 / p99 | 8.6 / 13.5 / 16.6 ms | 12.1 / 17.5 / 21.7 ms |

The wgpu numbers come from the openOMSI release built two days earlier than the mX build. The
main pass, which takes most of the GPU time, runs in 5.1 ms on both.

## Crates

| Crate | Contents |
|-------|----------|
| [`mx`](crates/mx) | The public API. It re-exports the platform's backend. |
| [`mx-types`](crates/mx-types) | Data shared by the backends: formats, usages, states and descriptors. |
| [`mx-shader`](crates/mx-shader) | WGSL through naga to MSL, SPIR-V and HLSL, with the heap prelude. |
| [`mx-metal`](crates/mx-metal) | Metal 3 backend. |
| [`mx-vulkan`](crates/mx-vulkan) | Vulkan backend. |
| [`mx-dx12`](crates/mx-dx12) | Direct3D 12 backend. |
| [`mx-gl`](crates/mx-gl) | OpenGL / OpenGL ES backend (the bound tier). |
| [`mx-dx11`](crates/mx-dx11) | Direct3D 11 backend (the bound tier). |
| [`mx-upscale`](crates/mx-upscale) | The vendors' upscalers and frame generators on mX's objects: MetalFX (spatial, temporal, frame interpolation), DLSS (Super Resolution, Ray Reconstruction, Frame Generation), FSR 3.1 (upscaling, frame generation), XeSS (Super Resolution, XeSS-FG). |
| [`mx-noop`](crates/mx-noop) | The no-op backend: a device that draws nothing (dedicated servers, tests without a GPU). |
| [`wgpu-mx`](crates/wgpu-mx) | wgpu 29's API on mX. |
| [`mx-parity`](crates/mx-parity) | Tests that draw the same scenes with wgpu and with mX and compare the pixels. |

## Using mX

```toml
[dependencies]
mx = { git = "https://github.com/openOMSI-org/mX" }
```

A wgpu renderer can switch by replacing the crate behind the `wgpu` name:

```toml
[workspace.dependencies]
wgpu = { git = "https://github.com/openOMSI-org/mX", package = "wgpu-mx" }
```

`wgpu-mx` covers what openOMSI uses from wgpu, including ray queries. It does not offer binding
arrays; with mX, shaders reach textures through the heap instead.

The [guide](docs/GUIDE.md) explains the heap, bind groups, immediates and the shader prelude.

## Building and testing

You need Rust 1.88 or newer. On macOS, the Vulkan backend also needs MoltenVK and the Vulkan
loader (`brew install molten-vk vulkan-loader`).

```sh
cargo test --workspace
MX_BACKENDS=vulkan cargo test -p mx
cargo check -p mx-dx12 --target x86_64-pc-windows-msvc
```

The tests in [`crates/mx/tests`](crates/mx/tests) run on the GPU and check the pixels they read
back. [docs/TESTING.md](docs/TESTING.md) covers validation layers, the parity tests against
wgpu and the CI setup.

## Documentation

- [Guide](docs/GUIDE.md): how to use mX
- [Architecture](docs/ARCHITECTURE.md): design, binding model and synchronisation
- [Backend contract](docs/BACKEND_API.md): what every backend implements
- [Testing](docs/TESTING.md): the test suites and how to run them
- [Status](docs/STATUS.md): what is done and tested on each platform
- [Contributing](CONTRIBUTING.md)

## License

mX is free software under the [GNU Affero General Public License, version 3](LICENSE)
(`SPDX-License-Identifier: AGPL-3.0-only`), the same license as openOMSI.

mX is part of [openOMSI.org](https://github.com/openOMSI-org). The openOMSI name and logos fall
under openOMSI's [trademark policy](https://github.com/openOMSI-org/openOMSI/blob/main/TRADEMARKS.md),
and the license does not grant permission to use them.
