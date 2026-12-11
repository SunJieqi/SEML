import os

_kind = os.environ.get('WETP_TYPE', 'tiny')

if _kind == 'fixed':
    from WETP_fixed_version import *
elif _kind == 'flexible':
    from WETP_flexible_version import *
elif _kind == 'tiny':
    from WETP_tiny_version import *
else:
    raise ValueError(f'Unknown WETP type: {_kind}')