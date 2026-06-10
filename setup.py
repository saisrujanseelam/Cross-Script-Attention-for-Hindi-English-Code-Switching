from setuptools import setup, find_packages
from pathlib import Path

here = Path(__file__).parent
long_description = (here / "README.md").read_text(encoding="utf-8")
requirements = [
    line.strip()
    for line in (here / "requirements.txt").read_text().splitlines()
    if line.strip() and not line.startswith("#")
]

setup(
    name="morphological-adapters",
    version="1.0.0",
    description=(
        "Parameter-efficient adapters with morphological features for "
        "Hindi-English code-switched POS tagging."
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Sai Srujan Seelam",
    author_email="srujansai.666@gmail.com",
    url=(
        "https://github.com/saisrujanseelam/"
        "Cross-Script-Attention-for-Hindi-English-Code-Switching"
    ),
    license="MIT",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.9",
    install_requires=requirements,
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords=[
        "nlp",
        "code-switching",
        "pos-tagging",
        "adapters",
        "morphology",
        "hindi",
    ],
)
