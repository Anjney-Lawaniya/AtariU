from setuptools import setup, Extension
import pybind11

x = Extension(
    "mcts_9x9",
    ["../mcts_9x9.cpp"],
    include_dirs=[pybind11.get_include()],
    extra_compile_args=["/std:c++17"],
    language="c++"
)

setup(ext_modules=[x])