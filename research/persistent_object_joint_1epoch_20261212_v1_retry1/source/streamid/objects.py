"""P0 preserved exactly; revised persistent variants use a separate decoder."""
from .objects_p0 import Objects as P0Objects

class Objects(P0Objects):
    def forward(self,geometry,anchor_source,clouds,persistent_state=None,identity=None,state_prior=None):
        if persistent_state is None:return super().forward(geometry,anchor_source,clouds)
        from .persistent_decoder import decode_persistent
        return decode_persistent(self,geometry,anchor_source,clouds,persistent_state,identity,state_prior)
