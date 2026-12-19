from setuptools import find_packages, setup

setup(
    name="tinyformer_s_pbm_artery",
    version="0.1.0",
    description="TinyFormer-S-PBM training and inference pipeline for ultrasound carotid artery detection",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.10",
    install_requires=[
        "PyYAML>=6.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "pillow>=10.0.0",
        "opencv-python>=4.8.0",
        "tqdm>=4.66.0",
    ],
)
