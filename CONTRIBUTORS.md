# Contributors and attribution

This repository is a fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), hosted at [microsoft/llama.cpp-nd-usb4](https://github.com/microsoft/llama.cpp-nd-usb4).

- Upstream llama.cpp and ggml contributors are credited in [AUTHORS](AUTHORS) and the preserved Git history. Their work remains the foundation of this fork.
- The fork's Windows NetworkDirect transport, RPC mesh/cache optimizations, HIP kernels, Vulkan options, and associated tests were supplied in the tested `llama-push.zip` source archive. That archive has no Git history; its integration does not assign individual authorship beyond the attribution already present in the sources.
- Future fork contributors are credited through their commits and pull requests. Follow [CONTRIBUTING.md](CONTRIBUTING.md), describe the affected platforms, and include relevant correctness and performance results.

The project remains licensed under the [MIT license](LICENSE). Keep existing copyright notices and third-party license files intact; see [licenses](licenses) and the notices distributed with vendored dependencies. NetworkDirect providers, GPU drivers/SDKs, and model weights are separate dependencies with their own licenses.
