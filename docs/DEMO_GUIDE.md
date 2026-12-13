# Vision Vault v2 demo guide

Use the existing Windows runtime with Python 3.11.16, PyTorch 2.5.1+cu121, the RTX 4050 Laptop GPU (6 GB), and the cached SigLIP 2 Base patch16-224 revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`. The browser only needs access to loopback. The frontend is already built in this checkout.

```powershell
# Run from the repository root. Set this path to your configured runtime.
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1 -Root 'D:\VisionVault' -Device cuda -Port 8766
```

The example queries refer to the original local demo footage. Supply your own authorized media and verify its contents before demonstrating equivalent searches.

Wait for [readiness](http://127.0.0.1:8766/api/ready) to report `ready: true`, then open the [Library](http://127.0.0.1:8766/library). If the instance is already ready, use it directly.

1. Show the four local videos and point out each active sampling profile. To demonstrate indexing, use a separate authorized test library. Set `VV_DATA_DIR` to a new folder under the runtime's `temp` directory and start on another port. Select `mall 2.mp4`, choose **High Detail**, change the interval to 1 s, and choose **Upload and index**. Show the job progress and the saved Fixed profile with pHash off. Re-index it using **Adaptive** to show the replacement profile becoming active when the job completes.
2. In the installed Library, search for `green shirt` in Ranked mode. Filter to `mall 3.mp4` and 4–12 s. The reviewed result peaks near 6 s at a person in a green top on the escalator. With all videos selected, use `monitor` to show the physical monitor near 33:59 among the leading candidates.
3. Choose **Play segment** on the mall result. Show the peak timestamp, selected segment, timeline marker, keyboard seeking, and loop control. Segment bounds are approximate.
4. Choose **Image** and reuse a reference frame from the same mall clip. A local frame from the verified mall 3 segment is suitable. The matching source can be confirmed using the video filter. Image search opens in Strict.
5. Search for `an elephant in a forest` in Strict. The verified library returns **No confident match**. Open Analytics to show installation counters and the separately labeled historical QVHighlights measurements.

PyAV decodes real presentation timestamps. Fixed sampling selects periodic frames. Adaptive sampling can add frames when HSV color histograms or grayscale differences change. DCT perceptual hashing can reduce near-duplicates. SigLIP 2 embeds images and text, Chroma retrieves by cosine similarity, and temporal grouping produces playable intervals.

Global rank can favor visually similar backgrounds instead of a small garment. Ranked candidates need visual review. Strict cutoffs can reject real matches. Dense sampling and retained generations increase disk use. There is no frame-by-frame coverage guarantee or action understanding. The four-video local check and older QVHighlights study describe distinct evaluations.

- If readiness stays false, check the launcher output, `-Root`, the offline Hugging Face cache, and the pinned snapshot. The existing model does not need a second download.
- If CUDA runs out of memory, close other GPU workloads or lower `VV_BATCH` before starting. Keep the verified model and preprocessing for the installed library.
- If a duplicate upload leaves the old settings active, use **Re-index**. If a job fails, read the card's job message. The previous active index remains searchable.
- If playback fails, use the verified H.264 mall clip for the demo. Browser codec support varies. If the port is already in use, identify the listener or choose another loopback port.
