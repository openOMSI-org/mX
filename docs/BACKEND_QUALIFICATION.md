# Backend qualification and binding profiles

The current native API remains source-compatible. Do not change the default
behavior of existing callers during the openOMSI migration. New callers can
explicitly use the binding policy:

```rust
let effective = adapter.binding_profile(mx::BindingProfile::Bindless);
let source = effective.shader_source(standard_wgsl, bindless_wgsl);
```

Standard is the default policy and uses conventional root bind groups. Bindless
is an explicit preference, resolved from the adapter's native heap capabilities;
on a bound-tier adapter the policy resolves to Standard. The application must
select corresponding shader and binding variants. This policy does not remove
existing lowered heap shaders or disable native heap allocation, and it does
not make wgpu-mx a complete wgpu replacement.

## Qualification

Run from the repository root (Python 3 and a Rust toolchain):

```sh
python tools/backend_matrix.py --case dx11 --case dx12
python tools/backend_matrix.py --case vulkan --case gles --case gl
python tools/backend_matrix.py --case metal --case metal2
python tools/backend_matrix.py --case dx12 --hardware --native-bindless --release
```

Run only APIs available on the host. GL/GLES require the relevant context
libraries (and ANGLE on Windows where applicable); use Xvfb on headless Linux.
Metal2 is the forced bound-tier path, not proof of testing older physical
hardware. Results are in target/mx-backend-matrix/report.json and per-case logs.
A missing device, wrong API or failed pixel comparison fails the case.
Capability skips are reported separately; a pass is not proof of all features.
Hardware mode rejects CPU and virtual adapter types. Record the physical
GPU, driver, operating system and actual API alongside every report.

The suite exercises standard root bindings and existing heap shaders, including
a same-pixel comparison between both paths. On bound-tier hardware heap accesses
may be lowered to conventional bindings, not native bindless.

## Static review of the base revision (63cf910d)

| Priority | Finding | Required follow-up |
| --- | --- | --- |
| P0 | wgpu-mx direct and custom instance paths identify backends by host platform; adapter requests ignore options | Report actual backend, filter requests and surfaces, preserve GPU preference and software fallback semantics. DX11 has no ordinary wgpu backend identity; expose a truthful native extension instead of pretending it is DX12. |
| P0 | Direct wrapper reports all surfaces supported and no memory information | Delegate to native adapter and surface, verify memory reporting against driver budget and test unsupported surface handling. |
| P0 | wgpu-mx has panic-based resource creation paths and incomplete error scopes | Audit all creation, mapping and submit paths; recover from OOM/device loss without pretending invalid objects are valid. |
| P0 | DX11 native implementation is not yet qualified on physical legacy hardware | Run conformance, FXC shader compilation, resource lifetime and DXGI device-loss tests on real GPUs. |
| P1 | DX11 binding calls are issued per register and some copies stage through CPU | Profile with actual drivers; add hazard-aware state caching and batched bindings, then validate correctness and performance. |
| P1 | Staging and in-flight allocations can exceed idle pool bounds | Measure allocation high-water marks, resource retirement, command/descriptor pools and frame latency; add bounded admission/backpressure if demonstrated necessary. |
| P1 | Standard and native heap shader paths are not yet a complete automatic mode switch | Expand equivalence tests, define feature negotiation and validate both paths without changing existing callers. |
| P1 | Native interoperability needs qualification | Validate handles, resource states and synchronization contracts. Vendor effects and game-specific upscaler integration are outside this library qualification. |
| P2 | Performance comparisons must use equivalent rendering work | Compare against the pinned wgpu revision on the same adapter, settings and driver; record CPU/GPU timing, memory and frame-time percentiles. |

Do not promote mX as a universal replacement based only on CI software
renderers or compilation. Require same-scene correctness, repeated performance
and memory measurements, physical AMD/NVIDIA/Intel/Apple/mobile coverage
where applicable, and a documented rollback path. Faster on every GPU is a
goal, not a guarantee. Existing openOMSI integration should remain unchanged
until qualification and migration are complete.

## Library-only qualification

The PR CI runs native mX conformance, the wgpu-compatible API tests, and
the existing mx-parity reference suite on Vulkan and Direct3D 12. The
scheduled/manual Graphics qualification workflow increases the resource
churn workload to 512 rounds and archives per-backend JSON/logs and
synthetic benchmark output. Scheduled runs are active only after the
workflow lands on the default branch.

The benchmark rotates the order of three equal-output paths (wgpu,
Standard, heap) over 10, 100 and 1000 draw calls, with five samples per
configuration. Its end-to-end times include setup, recording, submission
and readback. They are descriptive, not a hard FPS threshold; hosted
software-renderer timings do not prove physical GPU performance. On a
bound tier the heap path uses lowered bindings, not native acceleration.

```sh
cargo test -p mx-parity --features vulkan --release synthetic_binding_benchmark -- --ignored --nocapture --test-threads=1
cargo test -p mx-parity --features dx12 --release synthetic_binding_benchmark -- --ignored --nocapture --test-threads=1
```

## First CI findings and fixes under review

The first isolated native DX11 run passed 31 tests and failed five.
The existing tests exposed uniform range and indirect instance semantics,
occlusion-query lifecycle, and an unavailable software-adapter memory
counter. The branch now includes fixes for these paths; none should be
declared resolved until the updated CI completes. The indirect draw
correctness fallback currently reads arguments on the CPU, which may
stall; replace it with a GPU-side path before claiming a performance win.
DX11 remains a native mX API: the wgpu wrapper must not misreport it as DX12.

Future release gates: full error-scope behavior, downlevel capability and
format/limit negotiation, bounded staging and resource caches, platform
surface/presentation coverage, and physical-device conformance. The public
API and existing default native behavior are retained throughout.

## Independent API jobs and memory regression checks

Every pull request runs independent jobs for DX11, DX12, Vulkan, desktop
OpenGL, OpenGL ES, and hosted Metal. Windows uses WARP and Linux uses
Mesa software renderers; these exercise correctness, not physical GPU speed.
Vulkan validation errors fail the backend report. Metal runs a device-open
probe and executes the runtime suite when the hosted device is usable;
otherwise its summary explicitly states runtime is not qualified. A
trusted self-hosted Mac labeled `mx-metal` can run strict physical
qualification from main through Graphics qualification (manual
`metal_hardware` input or the `MX_METAL_HARDWARE=true` repository variable
for scheduled runs). Do not run untrusted PR code on that machine.

The memory stress test checks byte-for-byte buffer upload/copy/readback,
device loss and exact texture/buffer heap slot retirement. The isolated
test process is sampled at synchronized checkpoints with psutil. PR jobs
run 256 rounds; scheduled/manual qualification runs 512. Sustained RSS
growth exceeding 64 MiB after the first half of the workload fails the
check. This is a conservative regression heuristic, not proof of absence
of leaks; RSS is not dedicated VRAM, and allocator/driver caching can
affect the result. Existing hardware VRAM accounting checks remain.

```sh
python -m pip install psutil==7.2.1
MX_BACKENDS=vulkan MX_TEST_EXPECT_BACKEND=vulkan python tools/memory_stress.py --rounds 256
```

The memory script writes its checkpoint series, growth, test return code
and verdict to `target/mx-memory/report.json`, alongside the complete
test log. CI uploads these and the API conformance reports even on failure.
