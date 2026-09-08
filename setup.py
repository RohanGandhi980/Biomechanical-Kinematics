from setuptools import setup, Extension
import pybind11

ext_modules = [
    Extension(
        "st_kinematics_cpp",
        ["st_kinematics.cpp"],
        include_dirs=[
            pybind11.get_include(),
            "/opt/homebrew/include/eigen3"  # M3 Apple Silicon Homebrew path
        ],
        language="c++",
        extra_compile_args=["-std=c++17", "-O3", "-arch", "arm64"],
        extra_link_args=["-arch", "arm64"],
    )
]

setup(
    name="st_kinematics_cpp",
    ext_modules=ext_modules,
)