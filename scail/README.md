# Paw Studio recovery build

Pet-7 produced a human in the flag clip. This version returns to the standalone pet reference, original photo, I2V acceleration and motion guide used by Pet-6. It removes the room reference and relighting adapter from the active workflow. Cached files remain on disk. The motion seed is fixed per window. The opening pet image still varies on request. The final blend retains camera matching and lectern protection.

## Short test

In Advanced settings, choose Preview upright pet. The displayed preview is selected automatically. Check the markings and proportions. Test first half-second generates up to 13 frames using that same pet and quality. This is optional and uses GPU time. It does not launch a full render. The full render starts from scratch and may differ because the model sees more motion. If the test shows a human, stop the pod and save the preview for diagnosis. No need to retry prompts.

For the flag clip, use “The black and white cat speaks behind the lectern, grips the flag with both front paws and lifts it over its face.”

## Deployment

Use 35 GB container disk, a persistent 120 GB volume mounted at /workspace, studio_password secret and HTTP port 7860. Reuse the Pet-6 volume. Existing unused model files are retained. The app checks available space before downloads. Verify the pod shows Stopped after use. Persistent storage continues to incur charges.

CI validates the ComfyUI graphs on CPU and checks the preview route using simulated input. No video inference is run in CI.
