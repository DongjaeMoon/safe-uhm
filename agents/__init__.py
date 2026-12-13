"""Load agents on demand so PyTorch baselines do not require JAX/Flax."""
from importlib import import_module

_CLASSES = dict(fql='FQLAgent', ifql='IFQLAgent', iql='IQLAgent',
                rebrac='ReBRACAgent', sac='SACAgent', uhm='UHMAgent',
                safe_uhm='SafeUHMAgent', dtd='DTDAgent', mbtd='MBTDAgent', ghm='GHMAgent')


def __getattr__(name):
    if name == 'agents':
        value = {key: getattr(import_module('agents.' + key), cls) for key, cls in _CLASSES.items()}
    else:
        module = next((key for key, cls in _CLASSES.items() if cls == name), None)
        if module is None:
            raise AttributeError(name)
        value = getattr(import_module('agents.' + module), name)
    globals()[name] = value
    return value
