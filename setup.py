import os
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

this_dir = os.path.dirname(os.path.abspath(__file__))
attn_dir = os.path.join(this_dir, "mosaic", "attention")


def parse_requirements(filename="requirements.txt"):
    """Read a requirements file into a list of PEP 508 requirements.

    Comment and pip option lines (``--extra-index-url``) are skipped: they mean
    something to ``pip install -r`` but not to ``install_requires``.
    """
    path = os.path.join(this_dir, filename)
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [
            line.strip()
            for line in f
            if line.strip() and not line.startswith("#") and not line.startswith("-")
        ]


# topk.cu and thread_worker.cc are deliberately absent from `sources`: they are
# #included by attention_gpu.cu and attention.h, and must not be compiled twice.
cuda_extension = CUDAExtension(
    name="mosaic.attention._attention",  # must match mosaic/attention/__init__.py
    sources=[
        os.path.join(attn_dir, "attention.cu"),
        os.path.join(attn_dir, "blockmetatable.cu"),
        os.path.join(attn_dir, "attention_cpu.cu"),
        os.path.join(attn_dir, "attention_gpu.cu"),
        os.path.join(attn_dir, "FBGEMM/src/Utils.cc"),
        os.path.join(attn_dir, "FBGEMM/src/RefImplementations.cc"),
        os.path.join(attn_dir, "FBGEMM/src/FbgemmBfloat16ConvertAvx2.cc"),
    ],
    include_dirs=[
        os.path.join(attn_dir, "FBGEMM/include"),
        attn_dir,
    ],
    # No -gencode here: an explicit arch flag would suppress TORCH_CUDA_ARCH_LIST.
    extra_compile_args={
        "cxx": ["-O3", "-std=c++17", "-fopenmp", "-mavx2", "-mfma", "-fPIC"],
        "nvcc": [
            "-O3",
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-Xcompiler", "-fopenmp",
            "-Xcompiler", "-mavx2",
            "-Xcompiler", "-mfma",
        ],
    },
)

readme_path = os.path.join(this_dir, "README.md")
long_description = ""
if os.path.exists(readme_path):
    with open(readme_path, encoding="utf-8") as f:
        long_description = f.read()

setup(
    name="mosaic",
    version="0.0.1",
    packages=find_packages(),
    ext_modules=[cuda_extension],
    cmdclass={"build_ext": BuildExtension},
    install_requires=parse_requirements("requirements.txt"),
    python_requires=">=3.10",
    long_description=long_description,
    long_description_content_type="text/markdown",
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
)
