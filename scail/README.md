# Paw Studio Pet-7

Experimental [SCAIL-2](https://github.com/zai-org/SCAIL-2) replacement with DPO, relighting and six-step T2V Lightx2v. There are no H3 dependencies. GPU memory use, quality and render time require a real GPU test.

## Deployment

Keep the previous image tag for rollback. Use the private template with a 35 GB container disk, 120 GB persistent volume mounted at /workspace, studio_password secret, port 7860 HTTP and a CUDA 13 compatible host. L40S 48 GB is the test target. Reuse the same volume for cached models. Allow approximately 2.5 GB extra for the two new adapters if upgrading from Pet-6. Existing unused weights stay on the volume. The app checks available space before downloads. Verify that Runpod shows Stopped after use. Persistent storage continues to incur charges.

## One short test

Use the 81-frame flag clip and the clearest pet photo first. Select the speaker and check the highlighted hands and lectern. Under Advanced settings choose Preview pet in scene. Check the cat's size, face and chest and the reconstructed background. Select Use this preview for the video and generate one Draft. Download the result and the silent version before blending. Look for eye and mouth movement before the lift, stable background and contact at both flag corners. Compare grip and edges between both files.

An optional action is “The small black and white cat speaks, reaches out with both paws, grips the two top corners of a red flag and raises it over its face.”

## Implementation and limits

Klein reconstructs the hidden background in the opening frame once per clip and selection. A second edit uses a narrower silhouette and preserves reach cues. The layout is a guide. Relative width and pose can drift. The first uploaded photo supplies an additional identity view when segmentation succeeds. The room is a separate background reference. SCAIL generates subsequent background pixels inside the original person mask. The output tracker extends the blend for connected animal contours while excluding detected props.

The motion guide estimates head position from the upper silhouette. Unusual poses and occlusion can defeat this estimate. Postprocessing bounds shadow and neutral color corrections over neighboring frames. Preview retries vary the still seed. Motion seeds are fixed per window. GPU results can still differ between runs.

CI checks model metadata, graph wiring and synthetic tracking, compositing and reference inputs on CPU. It does not render a video. No user media is included in the Docker image.
