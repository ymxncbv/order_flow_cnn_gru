"""Entry point for `huey_consumer`: importing this module registers every task with the
Huey instance before the consumer starts dequeuing (huey_app.py alone does not import
tasks.py, so pointing the consumer at the bare huey instance leaves tasks unregistered).
"""
from webapp.backend.app.huey_app import huey
from webapp.backend.app import tasks  # noqa: F401  (registers @huey.task functions)

__all__ = ["huey"]
