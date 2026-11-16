# Windows NetworkDirect / USB4 fork

This fork integrates the tested `llama-push.zip` changes with the repository's newer upstream `master`. The archive was based on upstream commit `91f8c9c5fb038c086e13e9cd823c29b33b07ba54` (2026-07-27); its delta is merged rather than copying the old source tree over newer upstream work.

Included features:

- Optional Windows NetworkDirect (ND) transport, including the fixed-frame USB4 provider path.
- RPC graph UID caching/replay, transmitted use counts, optional fused result reads, and direct three-host mesh execution.
- AMD HIP kernels and opt-in Vulkan/tensor-parallel transfer and reduction optimizations.
- CPU/loopback regression tests and manual multi-device fixtures.

The current upstream functionality, [MIT license](../LICENSE), [AUTHORS](../AUTHORS), and dependency notices are retained. See [CONTRIBUTORS.md](../CONTRIBUTORS.md) for attribution.

## Requirements and compatibility

- Git, CMake, and a C++17 compiler. On Windows, use a Visual Studio Developer PowerShell with the C++ workload and the desired target architecture initialized.
- For ND builds, a [Microsoft NetworkDirect SDK checkout](https://github.com/microsoft/NetworkDirect) including `src/ndutil` and generated `ndstatus.h`.
- For actual ND transfers, compatible Windows, hardware, and an installed/registered NetworkDirect provider. The SDK alone does not provide a driver.
- For HIP or Vulkan, the corresponding supported GPU, driver, and development SDK. For the archive's specific Radeon 8060S/gfx1151 stack and provider pairing, see the [HIP full-mesh guide](../tools/rpc/README.md#windows-hip-full-mesh-quick-start).
- Model weights obtained separately, with sufficient GPU memory, physical RAM, and Windows commit headroom.

All peers must run binaries built from the same fork revision. The merged private RPC protocol is **128.4.0 / NDBOUND2**, not upstream RPC v10 or the archive's 128.3.3 / NDBOUND1 protocol. Do not mix these versions. ND uses NDR3 / NDM2 fixed frames. Historical performance numbers in the full-mesh guide describe the pre-merge archive, not a guarantee or a hardware validation of this merge. Worker use-count restoration is enabled by default; `GGML_RPC_USE_COUNTS=0` disables it for comparison.

RPC has no authentication. Bind only to intended interfaces on a trusted network; never expose the RPC server to the Internet or a sensitive environment. Do not disable firewall/security policy to work around setup failures.

## Clone and CPU/TCP build

The default branch is `master`, not `main`:

```powershell
git clone https://github.com/microsoft/llama.cpp-nd-usb4.git
Set-Location .\llama.cpp-nd-usb4
cmake -S . -B build-rpc -DGGML_RPC=ON -DGGML_BACKEND_DL=OFF `
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF `
  -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
if ($LASTEXITCODE) { throw 'Configure failed' }
cmake --build build-rpc --config Release --target llama-cli llama-server ggml-rpc-server `
  test-rpc-graph-cache test-rpc-cachefusion test-rpc-usecounts test-meta-backport test-arg-parser --parallel 4
if ($LASTEXITCODE) { throw 'Build failed' }
```

Disabling OpenSSL is suitable for these local tests and local model files; enable and provision OpenSSL for HTTPS downloads. Add [HIP or Vulkan build options](build.md) when building for those accelerators. Use a fresh build directory when changing compiler, target architecture, or GPU backend.

Visual Studio generators put executables under `build-rpc\bin\Release`; Ninja normally uses `build-rpc\bin`. The examples below use `$bin`:

```powershell
$bin = (Resolve-Path .\build-rpc\bin).Path
if (Test-Path "$bin\Release") { $bin = Join-Path $bin Release }
& "$bin\llama-server.exe" --list-devices
if ($LASTEXITCODE) { throw 'Device enumeration failed' }
ctest --test-dir build-rpc -C Release --output-on-failure `
  -R '^(test-rpc-graph-cache|test-meta-backport|test-arg-parser)$'
if ($LASTEXITCODE) { throw 'Regression tests failed' }
```

Without an endpoint, `test-rpc-graph-cache` checks cache bounds/eviction and ND frame/alignment/closure policy without hardware. For a loopback integration test, start a two-device CPU worker in a separate Developer PowerShell:

```powershell
& "$bin\test-rpc-graph-cache.exe" --serve 50052
```

In the original shell:

```powershell
$env:GGML_RPC_GRAPH_CACHE = '1'
$env:GGML_RPC_USE_COUNTS = '1'
$env:GGML_RPC_EARLY_CLOSE = '1'
& "$bin\test-rpc-graph-cache.exe" --endpoint 127.0.0.1:50052
if ($LASTEXITCODE) { throw 'RPC replay/invalidation/reconnect test failed' }
```

Expect `GRAPH_CACHE_POLICY_PASS`, `META_BACKPORT_PASS`, and `GRAPH_CACHE_RPC_PASS` in the corresponding tests. Stop the worker with Ctrl+C when finished. Manual cache-fusion/use-count and Vulkan fixtures are described by their executable's usage; they are not a substitute for real ND/GPU validation.

## Enable NetworkDirect

First generate the SDK status header if the SDK build has not done so. Run in an initialized Visual Studio Developer PowerShell; paths are examples:

```powershell
$nd = 'C:\sdk\NetworkDirect'
$ndInclude = Join-Path $nd 'out\Release-x64\include'
New-Item -ItemType Directory -Force $ndInclude | Out-Null
mc.exe -h $ndInclude -r $ndInclude "$nd\src\ndutil\ndstatus.mc"
if ($LASTEXITCODE) { throw 'NetworkDirect header generation failed' }
cmake -S . -B build-nd -DGGML_RPC=ON -DGGML_RPC_ND=ON "-DGGML_RPC_ND_SDK=$nd" `
  -DGGML_BACKEND_DL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF `
  -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
if ($LASTEXITCODE) { throw 'ND configure failed' }
cmake --build build-nd --config Release --target llama-server ggml-rpc-server test-rpc-graph-cache --parallel 4
if ($LASTEXITCODE) { throw 'ND build failed' }
```

Use the [full-mesh quick start](../tools/rpc/README.md#windows-hip-full-mesh-quick-start) for the complete HIP compiler/runtime layout, three-host topology, environment variables, model shards, and launch commands. Copy matching binaries and their required runtime libraries to every host, respecting redistribution licenses.

## Single-worker usage

For a basic CPU/TCP check, start a loopback-only worker:

```powershell
& "$bin\ggml-rpc-server.exe" -H 127.0.0.1 -p 50052
```

In another shell using the same build:

```powershell
& "$bin\llama-cli.exe" -m 'D:\models\model.gguf' `
  --rpc 127.0.0.1:50052 -ngl 99 -p 'Explain distributed inference briefly.' -n 64
```

For real ND, use the intended private network interface instead of loopback. Set `GGML_ND_ADDR` when the RDMA interface differs from the TCP interface, and set `GGML_RPC_DEBUG=1` on both peers. A working TCP connection or HTTP endpoint does not prove ND activation: require `NetworkDirect activated:` for every expected link and treat fallback as a failed ND measurement. See [RPC usage and troubleshooting](../tools/rpc/README.md) for full details and opt-in settings.

## Validation boundaries

CPU and TCP loopback tests can verify protocol compatibility, graph replay, invalidation, reconnect behavior, and tensor-parallel core correctness without a model download. They cannot establish ND provider/kernel compatibility, HIP/Vulkan kernel correctness, three-host mesh correctness, model quality, or throughput. Re-run those checks on the target hardware after merging or upgrading drivers, SDKs, or Windows.
