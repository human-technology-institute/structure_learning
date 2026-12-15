import os
from setuptools import setup

ext_modules = []
cmdclass = {}

if os.environ.get("BUILD_CPP", "0") == "1":
    from pybind11.setup_helpers import Pybind11Extension, build_ext

    ext_modules = [
        Pybind11Extension(
            "structure_learning.data_structures.dag_to_cpdag",
            ["src/structure_learning/data_structures/dag_to_cpdag.cpp"],
            cxx_std=17,
            extra_compile_args=["-O3"],
            optional=True,
        )
    ]

    cmdclass = {"build_ext": build_ext}

setup(
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)