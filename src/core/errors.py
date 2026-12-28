"""Admission errors shared by the synchronous runtime and API."""


class BusyError(RuntimeError):
    pass


class UnavailableError(BusyError):
    """The engine cannot accept new work even if the queue has space."""
