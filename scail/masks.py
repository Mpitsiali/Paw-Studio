"""Use the upright pose and a second view of the same pet's natural coat."""
import torch
import torch.nn.functional as F
from comfy_extras.nodes_scail import _render_mask_as_identity, _render_colored_masks


def reference_views(upright, ref, photo, detail):
    """Align the same blue identity across views without stretching or clipping."""
    if not ref.any():
        raise ValueError('No animal found in the upright preview. Try another preview.')
    # An empty mask or a whole-frame detection is not a useful second view.
    visible = detail[0,:,:,2] > .5
    coverage = visible.float().mean().item()
    if not .015 <= coverage <= .97:
        print('Paw: original photograph mask unreliable, using upright view only.')
        return upright, ref
    points = visible.nonzero()
    top,left = points.amin(0).tolist()
    bottom,right = (points.amax(0)+1).tolist()
    h,w = upright.shape[1:3]
    scale = .94*min(h/(bottom-top),w/(right-left))
    size = (max(1,round((bottom-top)*scale)),max(1,round((right-left)*scale)))
    y,x = (h-size[0])//2,(w-size[1])//2

    def fit(batch, template, mode):
        cropped = batch[:1,top:bottom,left:right,:3].movedim(-1,1)
        resized = F.interpolate(cropped.float(),size=size,mode=mode)
        padded = torch.zeros_like(template[:1])
        padded[:,y:y+size[0],x:x+size[1]] = resized.movedim(1,-1).to(template)
        return torch.cat((template,padded),dim=0)

    return fit(photo,upright,'bilinear'), fit(detail,ref,'nearest-exact')


class PawMotionMasks:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'subject':('MASK',),'reference':('SAM3_TRACK_DATA',),
                            'plate':('IMAGE',),'upright':('IMAGE',),'photo':('IMAGE',),'detail':('SAM3_TRACK_DATA',)}}

    RETURN_TYPES = ('IMAGE','IMAGE','IMAGE','IMAGE')
    FUNCTION = 'make'
    CATEGORY = 'Paw'

    def make(self,subject,reference,upright,photo,detail,plate):
        import torch
        primary = _render_colored_masks(reference,'black')
        visible = primary.amax(-1,keepdim=True)>.5
        coverage = visible.float().mean().item()
        if not .003 < coverage < .95:
            raise ValueError('Could not isolate your pet. Try another scene preview.')
        views, masks = reference_views(upright,primary,photo,_render_colored_masks(detail,'black'))
        # Visual identity is isolated from room lighting. The extra white mask
        # tells SCAIL that the reconstructed room is valid background evidence.
        views = views*(masks.amax(-1,keepdim=True)>.5).to(views)
        clip = views[:1]
        clean = F.interpolate(plate.movedim(-1,1),size=views.shape[1:3],
                              mode='bilinear',align_corners=False).movedim(1,-1)
        views = torch.cat((views,clean.to(views)),dim=0)
        masks = torch.cat((masks,torch.ones_like(primary)),dim=0)
        return _render_mask_as_identity(subject,'white'),masks,views,clip
