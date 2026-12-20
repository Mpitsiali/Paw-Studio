# Paw Studio motion test

Experimental [SCAIL-2](https://github.com/zai-org/SCAIL-2) replacement, based on the [ComfyUI example](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_wan21_scail2_character_replacement.json). The published image uses the FP8 model with DPO and six-step Lightx2v. It uses SAM 3.1 for the selected performer and upright FLUX.2 Klein pet image. Original RGB video and matching masks drive SCAIL-2. No H3 checkpoints are loaded. The source audio is restored after rendering.

## Test

Keep the previous Henge tag for rollback. Use the private template with 35 GB container disk, 120 GB persistent volume at /workspace, studio_password secret, port 7860, and a CUDA 13 compatible host. Reusing the Henge volume avoids downloading shared weights. The app checks available space before downloads. L40S 48 GB is a test target. GPU performance and quality are unverified.

Use the short flag clip and one clear pet photo. Select the speaker and check the highlight on the hands. In Advanced Settings preview the upright pet and choose Use this preview. Optionally describe the visible action, for example “The black and white cat reaches both forepaws outward, grips the two top corners of a red flag and lifts it over its face behind two microphones.” Generate one Draft and download both the regular video and the silent version before blending. This costs a single generation. Check paws and grip during the lift. Movement present only before blending indicates the composite is clipping the arms. Missing movement in both versions indicates a problem upstream of compositing.

The CPU workflow uses temporary placeholder files to validate node connections. No weights or user media are bundled. Automatic stop is inherited from the studio. Verify Stopped in Runpod after downloading. Persistent storage still incurs charges.

## Coat and proportions test

Upload the clearest pet photo first, ideally with the face, chest and paws visible. All photos inform the upright preview. The first photo also provides a second masked view to SCAIL-2 for the original markings. The app falls back to one view when the photo mask is empty, tiny or nearly full frame. Motion settings and model weights are unchanged. Compare the preview against the original before rendering. If the preview already shows human shoulders or the wrong chest pattern, use Try another preview.

The blended export estimates color and exposure shifts from nearby background patches across frames. Its transition is confined to the first two mask pixels, with a limited luminance adjustment to keep fur detail. The silent raw export is unchanged for comparison. These steps cannot recreate fur missing from the generated video.

## Automatic pet outline

The source track still drives motion. After generation a second SAM 3.1 pass tracks animals on the raw frames. Only a clear match to the selected performer can extend the final blend. Nearby connected fur and ear shapes can cross the source outline. Detected props remain protected. Missing, ambiguous or excessively large additions fall back to the original mask. This costs extra tracking time, uses the same model cache and runs automatically. The silent raw download still shows the prediction before blending.

## Natural coat test

The driving guide reduces fabric detail and contrast within the original performer. The source remains available to the final blend. Narrow extremities, detected props and the outline retain motion cues. Interior detail correction now responds to the relative sharpness of the original and the render, without sharpening the pet by default. Reference preparation favors a compact animal body and small paws. Black and white cat descriptions are normalized to reduce accidental wardrobe cues.

Try the same flag clip and first photograph. A suitable action is “The small black and white cat reaches out, grips the two top corners of a red flag with its paws and lifts it over its face.” Check the upright preview before rendering. Coat, limb size and natural movement remain generation-dependent.
