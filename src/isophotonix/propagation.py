"""Offline phase budgets for paired, qualified straight-guide effective indices."""
from ._resources import activate_backend

activate_backend()
from backend.propagation import compare_propagation, propagation_csv, read_propagation

__all__ = ['compare_propagation', 'propagation_csv', 'read_propagation']
