# Paw Studio scene previews

Upload a continuous clip and one to four photos of the same pet. Click a person visible in the opening frame. The first photo also serves as a separate identity reference. The optional action field can stay empty.

The tracking mask selects a local crop and marks the performer for FLUX.2 Klein. The image editor sees the source pose, lighting and surroundings alongside all the pet photos. The preview restores original pixels outside the mask. Framing hints come from mask coverage and frame boundaries. The video workflow asks SAM for held objects, handheld devices and foreground furniture. These broad prompts can miss objects. The animal track closest to the selected region supplies a masked reference and a square visual crop. A missing or ambiguous match stops the job before motion sampling. This is a geometric check and cannot verify likeness or anatomy.

Under Advanced settings choose Preview pet in scene to inspect the still before rendering. Test first half-second uses the same preview for up to 13 frames. Both use GPU time. The full render starts separately and can differ. The app does not split camera cuts or identify a new subject after a cut. Use 0.5 to 10 seconds per continuous shot.

## Deployment and validation

Use 35 GB container disk, a persistent 120 GB volume at /workspace, studio_password secret and HTTP port 7860. Reuse an existing model volume. Verify that Runpod shows Stopped after use. Persistent storage continues to incur charges.

The image uses the existing SCAIL model manifest. CI tests geometry, masks, compositing, route handling and graph wiring on CPU. It does not generate media or establish visual quality. No comparison frame or user photo is bundled.

Before wider use, compare the still and rendered movement across unrelated close-ups, full-body movement, off-center subjects, scenes with other people and object interactions. Use different pets and camera positions. Check identity, pose, foreground preservation and continuity independently.
