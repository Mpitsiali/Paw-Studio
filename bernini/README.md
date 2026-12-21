# Paw Studio with Bernini-R

This experimental build uses [ComfyUI's Bernini-R workflow](https://comfy.org/hub/workflows/bernini-r-video-edit/) in reference-guided video editing mode. No fal.ai account, additional model service or manual graph setup is needed. It uses [Comfy-Org FP8 weights](https://huggingface.co/Comfy-Org/Bernini-R) for both noise stages. It runs the renderer without ByteDance's optional prompt planner. It has not been quality-tested on a GPU.

## Deployment

The bernini-test workflow publishes a separate immutable GHCR tag and a private Runpod template artifact after CPU tests. Use an L40S or other 48 GB CUDA 13 compatible host, 35 GB container disk, persistent volume at /workspace, studio_password secret and HTTP port 7860. Set the username to studio when prompted by your browser. The service uses the pod credentials for its 10-minute inactivity stop. Check that the pod actually stops since a failed stop request can leave compute charges running. Persistent storage remains billable.

The 120 GB template fits this model set in isolation. Leave about 34 GB free on a volume with a complete SCAIL cache. A volume containing several generations of weights may need more space. No files are automatically evicted. The app checks available space before downloading and resumes interrupted transfers. Stop the pod immediately on storage or startup errors.

## Low-cost test

Use the same short shot, original pet photo and optional instruction that worked in HappyWan. Click the person and check the highlighted selection. Under Advanced settings, Test first second generates up to 25 frames at the selected quality. It consumes GPU time. The full edit runs separately. If the short source already lasts about one second, generate it directly to avoid duplicate work.

Draft uses about 230k pixels, six accelerated steps and smaller reference inputs. Standard uses about 400k pixels and six accelerated steps. High uses about 400k pixels, 40 steps and guidance 5 without the acceleration adapter. High is substantially more expensive. All modes preserve the source aspect ratio and original audio and export at 24 fps.

The model sees the unmarked video and up to four independent reference photos. SAM tracks the selected person. Their location guides the prompt and their mask limits the final composite. Bernini has no hard identity lock, so it may edit the wrong person or ignore a photo. The full-frame download in Advanced settings exposes the prediction before blending. Compare both exports for clipping or missing paws. Clips over 81 frames use overlapping windows with a short crossfade. Changes of shot, long occlusions and people crossing each other can cause drift. Use a single continuous shot for the first test.

## Verification

The build checks model metadata and all graph connections. CPU tests cover input routing, frame windows, video duration, audio, masks, and the native conditioning node with a stub encoder. These do not measure identity, pet anatomy, GPU memory requirements, speed or cost per successful render.
