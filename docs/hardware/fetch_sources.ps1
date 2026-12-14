# Download all official RDNA + Vulkan documentation sources into docs/hardware/sources/
# Re-runnable; skips nothing (curl -L overwrites). Requires internet + curl.exe (Win10+).
$ErrorActionPreference = "Continue"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$dst = Join-Path $here "sources"
New-Item -ItemType Directory -Force $dst | Out-Null

$files = @{
    "rdna1-isa.pdf"                = "https://gpuopen.com/download/RDNA_Shader_ISA_25September2020.pdf"
    "rdna1-architecture.pdf"       = "https://gpuopen.com/download/RDNA_Architecture_public.pdf"
    "rdna2-isa.pdf"                = "https://gpuopen.com/download/rdna2-shader-instruction-set-architecture.pdf"
    "rdna3-isa.pdf"                = "https://gpuopen.com/download/rdna3-shader-instruction-set-architecture-feb-2023.pdf"
    "rdna35-isa.pdf"               = "https://gpuopen.com/download/rdna35_instruction_set_architecture.pdf"
    "rdna4-isa.pdf"                = "https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf"
    "amd-rdna-fp16-gemm.html"      = "https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html"
    "vulkan-cooperative-matrices.html" = "https://github.khronos.org/Vulkan-Site/tutorial/latest/Advanced_Vulkan_Compute/09_Specialized_Math/02_cooperative_matrices.html"
    "vulkan-coopmatrix-ext.html"   = "https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_cooperative_matrix.html"
    "glsl-coopmatrix.html"         = "https://docs.vulkan.org/glslext/latest/glslext/khr/GLSL_KHR_cooperative_matrix.html"
    "vulkan-compute-guide.html"    = "https://docs.vulkan.org/guide/latest/compute_shaders.html"
    "vulkan-subgroups-guide.html"  = "https://github.khronos.org/Vulkan-Site/guide/latest/subgroups.html"
}
foreach ($name in $files.Keys) {
    $out = Join-Path $dst $name
    Write-Host "Downloading $name ..."
    curl.exe -sL -o $out $files[$name]
}
Get-ChildItem $dst | Select-Object Name, Length
