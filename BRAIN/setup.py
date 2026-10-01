from setuptools import setup, Extension
import pybind11

x = Extension(
    "mcts",
    ["../mcts.cpp"],
    include_dirs=[pybind11.get_include()],
    extra_compile_args=["/std:c++17"],
    language="c++"
)

setup(ext_modules=[x])