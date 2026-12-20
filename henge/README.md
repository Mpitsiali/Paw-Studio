# Paw Studio Henge test

This is a separate experimental build. It uses [Henge](https://github.com/alisson-anjos/Henge/tree/a9f5efa82087cbdb2a6a5396be98c2565304e00a) with SAM 3.1 selection, FLUX.2 Klein for reference preparation and MiniMax H3 with two selectable replacement methods. Model terms apply separately. The [MiniMax H3 community license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) excludes the EU including Cyprus. Obtain authorization before use there. The image contains no model weights.

## Before renting

1. Check that the Henge test build succeeded in GitHub Actions. Copy its exact image tag from the summary. The henge-template artifact records the settings and exact model downloads.
2. Duplicate the private Paw Studio template. Change the image to the new tag. Set container disk to 35 GB and a 120 GB volume disk (reuse the existing Henge cache) mounted at /workspace. Confirm HTTP port 7860, an empty start command and STUDIO_PASSWORD linked to the studio_password secret. Do not mount the already full Wan cache. Save this template.
3. Review the price and storage line. A 120 GB volume disk costs about $0.80 per day while stopped at $0.20/GB/month. Terminating deletes this disk and its cache. A separate network volume keeps billing after termination. See [Runpod storage](https://docs.runpod.io/pods/storage/types).

## First authorized test

Choose one L40S with 48 GB VRAM, preferably 125 GB system RAM and a CUDA 13 compatible host. Open HTTP 7860 and sign in as studio with your existing password. Confirm setup is progressing. If no service appears or startup loops, stop immediately. Automatic stopping depends on a working app and Runpod credentials.

Start with 01-paper.mp4 and one clear pet photo. Click inside the speaker's chest. Check the selection, then use Advanced settings to preview the opening. The default Animate opening frame method uses first frame propagation with four steps. Reject a preview that retains the human face or suit. If it looks good, check Use this preview and generate Draft. Download that result before switching methods. Select Replace character to preview a separate upright pet on a neutral background. It uses Character Swap v1.1 with eight steps, the pet reference and the uploaded photos. Check Use this preview and generate the same Draft clip. Each generation uses GPU time. Quality controls resolution in both methods. Download before leaving. Test 02-flag.mp4 for face occlusion before attempting the entire clip. Longer clips and High may exceed memory. SAM tracks microphones, paper and flags to keep them outside the edit. Missed detections can still cause artifacts.

The app accepts 0.5 to 10 seconds at 24 fps. Ten idle minutes include a final one-minute warning. Check Stopped in Runpod after every session. At $1.09/h each 10 minutes costs $0.18 plus disks. A first session lasting 30 minutes would cost $0.55 GPU and a cached 10-minute session $0.18 GPU. These are examples, not measured runtimes.
