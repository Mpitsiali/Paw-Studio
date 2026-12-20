"""Use the user-selected subject as the single blue SCAIL-2 identity."""
from comfy_extras.nodes_scail import _render_mask_as_identity, _render_colored_masks


class PawMotionMasks:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'subject':('MASK',),'reference':('SAM3_TRACK_DATA',)}}

    RETURN_TYPES = ('IMAGE','IMAGE')
    FUNCTION = 'make'
    CATEGORY = 'Paw'

    def make(self,subject,reference):
        ref = _render_colored_masks(reference,'black')
        if not ref.any():
            raise ValueError('No animal found in the upright preview. Try another preview.')
        return _render_mask_as_identity(subject,'white'),ref
