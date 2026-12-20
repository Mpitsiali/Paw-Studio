# Paw Studio · start here

**Keep your $20 until the GitHub build passes.** This is a single-user deployment kit. Use the image from the latest successful GitHub build. A real A40 run is still needed to verify memory use, visual quality, speed and Runpod shutdown.

## One-time setup before renting

1. Unzip **Paw-Studio.zip**. In GitHub Desktop, create a new repository called **Paw-Studio** in the parent folder of the extracted **Paw-Studio** directory, using that directory as the repository. Alternatively create an empty repository and copy the extracted contents into it. On Mac, press Command + Shift + . to show hidden files. Include **.github/workflows/image.yml**, **.dockerignore** and **.gitignore**. Commit the files to **main**, then Publish repository. Choose visibility deliberately. Check GitHub Actions and Packages allowances before publishing a private repository. No Runpod account credentials go in GitHub.
2. On GitHub, open **Actions → Build Paw Studio**. Wait for green. The summary shows a unique GHCR image address and the download size. The **paw-studio-template** artifact includes the filled-in template JSON, package versions and model checksums. If the build fails, resolve that before spending credits. A green build verifies CPU tests, public model access samples, imports, CUDA build, file handling and simulated rendering. It cannot test actual generation.
3. For the simplest pulls, open your GitHub profile → Packages → paw-studio → Package settings and make the package public **only if you want to share the app code and image publicly**. Otherwise use [Runpod registry credentials](https://docs.runpod.io/pods/templates/use-private-registries) for ghcr.io with a GitHub username and a classic token with read:packages access. Keep secrets out of the image.
4. Create a [Runpod secret](https://docs.runpod.io/pods/templates/environment-variables) named **studio_password** with a long unique password. Save it in your password manager. The HTTP proxy is internet-accessible. Everyone with this password shares the same project and can spend pod time.
5. In Runpod open **Pod Templates → New Template**. Save a private Pod template with the fields below. The JSON is a reusable configuration reference. No JSON import button is assumed. Saving a template and deploying a pod are separate steps. Stop here until ready to spend credits.

| Field | Value |
|---|---|
| Name | Paw Studio |
| Container image | Paste the exact ghcr.io address from the green build summary |
| Container disk | 25 GB |
| Volume disk | 120 GB, mounted at /workspace |
| HTTP ports | 7860 |
| Environment | STUDIO_PASSWORD = {{ RUNPOD_SECRET_studio_password }} |
| Container start command | Leave blank |
| TCP ports, SSH, Jupyter, network volume | Leave off |

Use the [custom template guide](https://docs.runpod.io/pods/templates/create-custom-template) if the console labels change. Reuse the same image tag and same pod to keep this cache. Deploying a fresh copy from a template creates an empty volume.

## When ready to spend

1. Open the saved template. Select **one on-demand NVIDIA A40, 48 GB VRAM**, at least **64 GB system RAM** (prefer 80+), CUDA 12.8 compatible host. Check the actual total hourly price. Avoid interruptible instances for the first test.
2. Click **Deploy**. Keep the Runpod console open. When available, choose **Connect → HTTP Service 7860**. Sign in as **studio** with your password. Image pulling happens before the progress screen can appear. If the pod fails to start or the page stays unavailable, stop it in the console. There is no watchdog before the app starts.
3. Wait for setup. It checks hardware, then downloads and verifies the files. If interrupted, restart the same pod or choose Resume setup. Start with a **one-second Draft**, using a clear full-body shot, one person, and one well-lit pet photo. Upload the clip and up to four photos of the same pet. Click the person in the first frame and check the green highlight. Watch the looping preview. Use **Change selection** if the highlight follows the wrong person.
4. Choose **Generate Video**, then **Download Video**. Save the result before the pod stops. The app accepts MP4/MOV clips of 0.5–10 seconds, at most 90 MB per upload request, and JPEG/PNG/WebP photos. Output is H.264 MP4 at 25 fps with source audio when present. Draft, Standard and High target 384, 512 and 640 pixels on the long edge.
5. **Stop immediately in Runpod when finished and confirm Stopped.** Restart using the same pod's Play button. GPU availability may change. Terminate after saving your work if you will be away for days. Termination erases this volume and a new deployment will download again.

## Budget

[Runpod's A40 listing](https://www.runpod.io/gpu-models/a40) gives $0.59/hour as an example. [Disk rates](https://docs.runpod.io/pods/storage/types) are $0.10/GB/month running and $0.20/GB/month for a stopped volume. Assuming 730 hours/month, 25 + 120 GB running adds about $0.020/hour. Budget **$0.61/hour** or about **one cent per minute**. Use the actual console quote. These scenarios assume the entire interval is billed, including image pull. They are estimates, not measured runtimes.

| Scenario | Assumed time | Approximate cost |
|---|---:|---:|
| First launch to ready, about 100 GB at 25–100 MB/s plus 5–15 min overhead | 22–82 min | $0.22–$0.83 |
| Same pod restart, cached files, including possible image pull | 3–15 min | $0.03–$0.15 |
| Example generation including loading models | 5–30 min | $0.05–$0.30 |
| Waiting for idle stop | 10 min | $0.10 |
| Stopped 120 GB volume | 1 day / month | $0.79 / $24 |

A slow connection, retries or slower inference can exceed these examples. At 5 MB/s, 100 GB alone takes about 5.6 hours ($3.39). **Stopped storage can consume $20 in about 25 days.** A day of stopped storage can cost more than downloading again. Keep the pod for closely spaced sessions. For infrequent sessions, terminate after saving the video. No hard dollar cap is implemented. Watch the balance during setup and generation.

## Safeguards and limits

- The app warns after nine idle minutes. **Keep working** resets the timer. Polling does not. After ten idle minutes it asks [Runpod to stop the pod](https://docs.runpod.io/pods/manage-pods) using the injected pod-scoped key. It never requests termination. Upload handling, setup, person selection, generation and serving a video hold the timer. Closing the tab does not cancel active work. A stalled job can keep billing. A crash, failed API request, permissions issue or unavailable host can prevent shutdown. Check the console. On failure it retries every 45 seconds. Do not rely on this as a spending cap.
- Uploaded media and results are temporary on the container disk. Replacing the clip clears the previous project. Stopping loses the project. Only model files persist. Only use media you have permission to process. This application is for a trusted single user.
- [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) creates an upright portrait from pet photos. [Wan Animate](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B-Diffusers) uses the portrait, pose, face crops and masks to replace the person. The two model cards list Apache 2.0. Redistribution would require preserving license and applicable notices. Baking roughly 100 GB into GHCR would make image transfers and rebuilds expensive. This build bundles the dependencies and a revision-locked manifest instead. It excludes duplicate root checkpoints. TorchVision detector weights are hashed in CI and downloaded directly on the pod to avoid republishing third-party weights.
- Four concurrent downloads support byte-range resume, retries, SHA-256 verification and atomic replacement. Unchanged verified files are reused. Files whose metadata changed are rehashed before any replacement. A server ignoring Range may require restarting a partial file. CI resolves public model revisions at build time. Keep the same tag for repeatability.
- Mask R-CNN selects the person on the first frame. [SAM 2.1 Large](https://huggingface.co/facebook/sam2.1-hiera-large) propagates the mask through the clip. Local motion estimates bridge up to four missed frames. ViTPose-H estimates body, face and hand landmarks inside the tracked box. Fast movement, occlusion, crossing people, faces out of view, or unusual animals can lead to identity changes, tracking loss or artifacts. The highlight shows the tracked mask across the clip. Pose and tracking results are reused until you select again or change clips. Realism and preservation of markings are unverified. Use a short clip with a clear subject.

## Foreground handling and longer shots

Clips run at 25 fps for up to 10 seconds. A full clip can take substantially longer to render than the original 12 fps version. The time estimates above are illustrative and have not been benchmarked for this version. Use the same volume so the download check reuses matching files. The added [Grounding DINO checkpoint](https://huggingface.co/IDEA-Research/grounding-dino-tiny) goes in the same cache as the other models.

During preview the app detects paper, banners, flags, microphones and lecterns. SAM 2.1 outlines those objects so the renderer can retain their pixels in front of the pet. Paired microphone lights also help preserve thin stems. The app chooses a seated portrait for a persistent microphone pair or a predominantly upper-body pose. Review the moving green highlight before generating. A long gap in the person mask keeps the source visible while tracking continues. A fully obscured ending skips the remaining generation steps. This can leave original hands or part of the speaker visible when the person is only partially hidden. Detection errors and scene cuts can still affect the result. The preview tests tracking and does not predict whether a generated paw will grip a prop accurately.

## Optional opening frame preview

After selecting the person and uploading the pet photos, open **Advanced settings → Preview pet in scene**. This uses the existing FLUX.2 Klein model to edit one frame. It costs GPU time but requires no additional weights. Check the markings, paws, and placement relative to props. Choose **Use this opening frame for the video** to reuse it, or leave it unchecked for the usual portrait workflow.

The preview uses the first frame and a green tint to identify the person for the image editor. The app restores detected foreground objects and the area outside the edit, uses a crop as the Wan character reference and conditions the start of the video with the edited scene. The opening is also kept in the final composite. Later frames can drift or jump, particularly when the animal and human have different proportions. The preview is temporary. Re-selecting a person or changing pet photos requires a new preview.

This experiment uses the existing FLUX and Wan weights. It has no Henge, MiniMax H3 or hosted API dependency. No pet or video files go into the Docker build.
