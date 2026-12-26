# Adapter types

These partial Pyright stubs describe the third-party calls used by the CPU adapters. They let the base development environment type-check calls without importing optional prediction runtimes. Opaque runtime objects and tensors remain dynamic. Keep these declarations in sync with the pinned dependencies and verify changes with the real model integration tests. The stubs are outside the package and never used for inference.
