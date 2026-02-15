"""Data sources for PyTorch, NumPy, SciPy, and JAX frameworks."""

from typing import List, Dict

# Documentation sources
DOCUMENTATION_SOURCES = {
    "pytorch": [
        "https://pytorch.org/docs/stable/index.html",
        "https://pytorch.org/tutorials/",
    ],
    "numpy": [
        "https://numpy.org/doc/stable/",
    ],
    "scipy": [
        "https://docs.scipy.org/doc/scipy/",
    ],
    "jax": [
        "https://jax.readthedocs.io/en/latest/",
    ],
}

# GitHub repositories with >3K stars
GITHUB_REPOS = {
    "pytorch": [
        {
            "url": "https://github.com/pytorch/examples",
            "stars": 23700,
            "description": "Official PyTorch examples for vision, text, and RL"
        },
        {
            "url": "https://github.com/jwyang/faster-rcnn.pytorch",
            "stars": 6300,
            "description": "Faster R-CNN implementation in PyTorch"
        },
        {
            "url": "https://github.com/p-christ/Deep-Reinforcement-Learning-Algorithms-with-PyTorch",
            "stars": 3700,
            "description": "Deep RL algorithms with PyTorch"
        },
    ],
    "numpy": [
        {
            "url": "https://github.com/numpy/numpy",
            "stars": 28000,
            "description": "NumPy core repository"
        },
    ],
    "scipy": [
        {
            "url": "https://github.com/scipy/scipy",
            "stars": 13000,
            "description": "SciPy core repository"
        },
    ],
    "jax": [
        {
            "url": "https://github.com/jax-ml/jax",
            "stars": 34800,
            "description": "JAX: composable transformations of Python+NumPy programs"
        },
        {
            "url": "https://github.com/pyro-ppl/numpyro",
            "stars": 2200,
            "description": "Probabilistic programming with NumPy powered by JAX"
        },
    ],
}


def get_all_sources() -> Dict[str, Dict[str, List]]:
    """Get all data sources organized by framework."""
    return {
        framework: {
            "docs": DOCUMENTATION_SOURCES.get(framework, []),
            "repos": GITHUB_REPOS.get(framework, [])
        }
        for framework in ["pytorch", "numpy", "scipy", "jax"]
    }


def get_framework_sources(framework: str) -> Dict[str, List]:
    """Get data sources for a specific framework."""
    return {
        "docs": DOCUMENTATION_SOURCES.get(framework, []),
        "repos": GITHUB_REPOS.get(framework, [])
    }
