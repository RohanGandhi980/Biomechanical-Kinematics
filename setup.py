
from setuptools import setup, Extension
import pybind11
import numpy as np
import os


eigen_path = "/opt/homebrew/include/eigen3" if os.path.exists("/opt/homebrew/include/eigen3") else "/usr/local/include/eigen3"

ext_modules = [
    Extension(
        name="st_kinematics_cpp",
        sources=["advanced_math_core.cpp"],
        include_dirs=[
            pybind11.get_include(),
            np.get_include(),
            eigen_path,  
            "/opt/homebrew/include",
            "/usr/local/include"
        ],
        language='c++',
        extra_compile_args=["-std=c++17", "-O3"]
    ),
]

setup(
    name="st_kinematics_cpp",
    version="1.0.0",
    ext_modules=ext_modules,
)