"""Avoid filesystem inspection for torch operator-registration diagnostics.

Only changes the filename:line string attached to registrations, never kernels.
Installed in this process; shared torch/torchvision files remain untouched.
"""
import sys


def frame_source(stacklevel):
    frame=sys._getframe(stacklevel)
    try:return f'{frame.f_code.co_filename}:{frame.f_lineno}'
    finally:del frame


def install():
    import torch._library.utils
    torch._library.utils.get_source=frame_source
