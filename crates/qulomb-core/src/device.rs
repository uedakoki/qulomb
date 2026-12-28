/// Execution device supported by the simulator core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// Host CPU execution.
    Cpu,
    /// Apple Metal execution through CubeCL/WGPU.
    Metal,
    /// NVIDIA CUDA execution through `CubeCL`.
    #[cfg(feature = "cuda")]
    Cuda,
    /// Explicit Vulkan execution through `CubeCL` and SPIR-V.
    #[cfg(feature = "vulkan")]
    Vulkan,
}
