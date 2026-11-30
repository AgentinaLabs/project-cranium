"""Model adapters package for Project Cranium."""

from cranium.adapters.base import ModelAdapter
from cranium.adapters.mock import MockModelAdapter

__all__ = ["MockModelAdapter", "ModelAdapter"]
