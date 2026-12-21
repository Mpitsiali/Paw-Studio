"""ComfyUI native Bernini-R reference-guided edit; one 4n+1 window per job."""
import json

NEGATIVE = '色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走'
ACCEL = 'lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors'


def node(kind, **inputs):
    return {'class_type':kind, 'inputs':inputs}


def tracking(name,w,h,length,point,source_size):
    anchor=dict(x=point[0],y=point[1],frame_width=source_size[0],frame_height=source_size[1],time_seconds=0.)
    binding=dict(id='performer',label='person',color='green',hex='#00ff00',
                 picture_slots=[1],anchors=[anchor])
    return {
        '1':node('HengeLoadShot',video=name+'/shot.mp4',pictures='[]',width=w,height=h,length=length),
        '2':node('HengeGuide',images=['1',0],representation='mask',bindings=json.dumps([binding]),
                 source_kind='human',segment_start=0.,sam_checkpoint='sam3.1_multiplex_fp16.safetensors',
                 body_model='sam_3d_body_dinov3_bf16.safetensors',preserve_objects='[]',
                 mask_settings=json.dumps({'expand':0,'temporal_expand':0})),
        '3':node('HengeMaskPreview',images=['1',0],mask=['2',1]),
        '4':node('HengeSaveVideo',images=['3',0],filename=name+'/preview.mp4',trim_frames=length,fps=24.),
        '5':node('MaskToImage',mask=['2',1]),
        '6':node('SaveImage',images=['5',0],filename_prefix=name+'/selection')}


def edit(name, video, photos, w,h,length, location, action, quality):
    assert length%4==1 and 5<=length<=81 and 1<=len(photos)<=4
    turbo=quality!='High'
    steps,cfg=(6,1.) if turbo else (40,5.)
    identities=', '.join('image'+str(i) for i in range(len(photos)))
    prompt=('You are a helpful assistant specialized in video editing with reference.\n'
            f'Replace only the person {location} in the source video with the actual pet shown in {identities}. '
            'Show one animal with the same markings, face, ears, coloring and natural body proportions as the reference. '
            'Remove the selected human body, hands and clothing. Follow the performance, gaze, expression and timing. '
            'Adapt the gestures to the animal’s anatomy, keeping contact with objects. Match the original lighting, '
            'focus and camera motion. Preserve foreground occlusions, other people and surroundings. '+action)
    g={
        '1':node('HengeLoadShot',video=name+'/'+video,pictures='[]',width=w,height=h,length=length),
        '2':node('CLIPLoader',clip_name='umt5_xxl_fp8_e4m3fn_scaled.safetensors',type='wan',device='default'),
        '3':node('VAELoader',vae_name='Wan2_1_VAE_bf16.safetensors'),
        '4':node('CLIPTextEncode',clip=['2',0],text=prompt),
        '5':node('CLIPTextEncode',clip=['2',0],text=NEGATIVE),
        '6':node('UNETLoader',unet_name='wan2.2_bernini_r_high_noise_fp8_scaled.safetensors',weight_dtype='default'),
        '7':node('UNETLoader',unet_name='wan2.2_bernini_r_low_noise_fp8_scaled.safetensors',weight_dtype='default'),
        '8':node('BasicScheduler',model=['7',0],scheduler='simple',steps=steps,denoise=1.),
        '9':node('SplitSigmas',sigmas=['8',0],step=steps//2),
        '10':node('KSamplerSelect',sampler_name='res_multistep'),
    }
    refs={}
    for i,photo in enumerate(photos):
        key=str(30+i)
        g[key]=node('LoadImage',image=name+'/'+photo)
        refs[f'reference_images.reference_image_{i}']=[key,0]
    g['11']=node('BerniniConditioning',positive=['4',0],negative=['5',0],vae=['3',0],
                 width=w,height=h,length=length,batch_size=1,source_video=['1',0],
                 ref_max_size=512 if quality=='Draft' else 848,**refs)
    for i,strength in enumerate((3.,1.5)):
        model=[str(6+i),0]
        if turbo:
            key=str(12+i)
            g[key]=node('LoraLoaderModelOnly',model=model,lora_name=ACCEL,strength_model=strength)
            model=[key,0]
        g[str(14+i)]=node('SamplerCustom',model=model,positive=['11',0],negative=['11',1],
                          sampler=['10',0],sigmas=['9',i],latent_image=['14',0] if i else ['11',2],
                          add_noise=i==0,noise_seed=703 if not i else 0,cfg=cfg)
    g['16']=node('VAEDecode',samples=['15',0],vae=['3',0])
    g['17']=node('HengeSaveVideo',images=['16',0],filename=name+'/window.mp4',trim_frames=length,fps=24.)
    return g


def examples():
    return [tracking('test',640,384,25,[.5,.4],(1280,720))]+[
        edit('test','shot.mp4',[f'photo{i}.png' for i in range(n)],640,384,25,'at center','',q)
        for q,n in [('Draft',1),('Standard',4),('High',2)]]
