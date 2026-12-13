"""The shared runtime's error taxonomy.

One class today: :class:`ConfigError`.  It lives here rather than in
``model_runtime`` so a sibling module (endpoint parsing, the generated-harness
providers) can raise the same class without importing the 4,500-line runtime --
and so the host repository's rebinding of ``model_runtime.ConfigError`` keeps
applying to every raise site.
"""

from __future__ import annotations


class ConfigError(Exception):
    """A model/harness configuration error.

    The host repository may replace this class at import time (for example GDP
    rebinds ``model_runtime.ConfigError`` to its own ``errors.ConfigError``) so
    callers keep their error hierarchy.  A raise site honours that rebinding only
    if it resolves the name at call time: ``raise config_error(message)``, below,
    does exactly that.

    Example:
        ``resolve_agent_selection(model="unknown")`` raises this error (or the
        host's rebound subclass).

    Counterexample:
        Do not catch broad ``Exception`` around a resolution call; that also
        hides transport and programming errors the caller must see.
    """


def config_error(message: str) -> BaseException:
    """The configuration error to raise, honouring a host's rebinding.

    The host may replace ``model_runtime.ConfigError`` with a class from its own
    hierarchy (GDP does).  A sibling module that raised ``errors.ConfigError``
    directly would bypass that rebinding, so the host's handler would see an
    uncaught internal error.  Resolve the name through the runtime module at call
    time instead.

    Example:
        ``raise config_error("unknown model %r" % name)`` raises whatever class
        ``model_runtime.ConfigError`` names when the line runs -- GDP's
        ``errors.ConfigError`` inside GDP, the shared class everywhere else.

    Counterexample:
        ``raise ConfigError("...")`` from a module that imported the class at
        import time does not follow a later rebinding; use this helper in a
        sibling module, and keep the plain raise inside ``model_runtime`` itself
        (whose own module attribute *is* the rebound name).
    """
    from . import model_runtime as _runtime

    return _runtime.ConfigError(message)
