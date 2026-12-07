"""What a host plugin lends Boann, by name (DamSafety Core 1.7.0 / Boann 6.6.1).

Until Boann moved into DamSafety Core, BoannGrid's `verify` command checked its fill against the
Runner's core/terrain.priority_flood by relative import. From Core that import points nowhere, so
the Runner now hands the function in here instead (DamSafety_Runner/core/__init__.py registers it,
lazily). Without a host it is absent and `verify` skips the outside oracle. (Boann 8.6.0: the
sub-grid-channel engine's channel builder, the other hook, went with that solver.)

    priority_flood(dem) -> filled dem (NaN = outlet)

Standard library only, like the rest of this folder."""

_HOOKS = {}
NAMES = ("priority_flood",)


def register(name, fn):
    """Lend Boann `fn` under `name` (one of NAMES); a later call replaces it."""
    if name not in NAMES:
        raise ValueError("unknown Boann host hook {!r} (known: {})".format(name, ", ".join(NAMES)))
    _HOOKS[name] = fn


def get(name):
    """The function registered under `name`, or None."""
    return _HOOKS.get(name)
