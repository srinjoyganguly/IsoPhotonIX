"""Offline strip and cosine S-bend insertion between fixed physical ports."""
from ._resources import activate_backend

activate_backend()
from backend.routing import route_ports

__all__ = ["route_ports"]
