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
| P1 | Vendor upscalers and frame generation need physical GPU validation | Separate SDK availability, API compatibility and device capabilities. Test initialization, resize, device loss, unsupported SDKs and shutdown; never advertise an unsupported combination. |
| P2 | Performance comparisons must use equivalent rendering work | Compare against the pinned wgpu revision on the same adapter, settings and driver; record CPU/GPU timing, memory and frame-time percentiles. |

Do not promote mX as a universal replacement based only on CI software
renderers or compilation. Require same-scene correctness, repeated performance
and memory measurements, physical AMD/NVIDIA/Intel/Apple/mobile coverage
where applicable, and a documented rollback path. Faster on every GPU is a
goal, not a guarantee. Existing openOMSI integration should remain unchanged
until qualification and migration are complete.
