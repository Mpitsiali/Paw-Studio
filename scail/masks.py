"""Bind an animal in the selected region and the original photo to one identity."""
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


def isolate(subject,reference,frame):
    """Choose the pet overlapping the selected person, excluding background animals."""
    import torch
    from comfy.ldm.sam3.tracker import unpack_masks
    h,w=frame.shape[1:3]
    target=subject[:1,None].float()
    # Undo the source video's padding before comparing with the scene still.
    mh,mw=target.shape[-2:]
    scale=min(mw/w,mh/h)
    rw,rh=round(w*scale),round(h*scale)
    x,y=(mw-rw)//2,(mh-rh)//2
    target=F.interpolate(target[:,:,y:y+rh,x:x+rw],size=(h,w),mode='nearest')[0,0]>.5
    packed=reference.get('packed_masks')
    ranked=[]
    if packed is not None and packed.shape[1]:
        candidates=unpack_masks(packed[:1]).to(target.device).float()
        for pet in F.interpolate(candidates,size=(h,w),mode='nearest')[0]>.5:
            overlap=(pet & target).sum().item()
            area=pet.sum().item()
            if overlap>=max(16,.08*target.sum().item(),.65*area):
                ranked.append((overlap/(area+target.sum().item()),pet))
    ranked.sort(key=lambda pair:pair[0],reverse=True)
    if not ranked or (len(ranked)>1 and ranked[0][0]-ranked[1][0]<.025):
        raise ValueError('Could not isolate one pet at the selected position. Try another preview.')
    mask=torch.zeros_like(frame[:1])
    mask[0,:,:,2]=ranked[0][1].to(mask)
    return mask


class PawMotionMasks:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'subject':('MASK',),'reference':('SAM3_TRACK_DATA',),
                            'upright':('IMAGE',),'photo':('IMAGE',),'detail':('SAM3_TRACK_DATA',)}}

    RETURN_TYPES = ('IMAGE','IMAGE','IMAGE','IMAGE')
    FUNCTION = 'make'
    CATEGORY = 'Paw'

    def make(self,subject,reference,upright,photo,detail):
        primary = isolate(subject,reference,upright)
        visible = primary[...,2:3]
        views, masks = reference_views(upright*visible,primary,photo,
                                       _render_colored_masks(detail,'black'))
        # Keep the room and other people out of the identity encoder.
        y,x = (visible[0,:,:,0]>.5).nonzero(as_tuple=True)
        crop = views[:1,int(y.min()):int(y.max())+1,int(x.min()):int(x.max())+1]
        h,w = crop.shape[1:3]
        side = max(h,w)
        dx,dy = (side-w)//2,(side-h)//2
        clip = F.pad(crop,(0,0,dx,side-w-dx,dy,side-h-dy))
        return _render_mask_as_identity(subject,'white'),masks,views,clip
