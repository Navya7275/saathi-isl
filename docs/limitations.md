# Limitations

Updated as the project grows. Honest list, not a disclaimer.

- **Not validated with deaf users.** I don't have access to deaf users or schools. The closest proxy is a signer-independent test split on INCLUDE (signers never seen in training). Real-world usefulness is unproven.
- **Small vocabulary.** Target is 30–50 signs. That covers short, high-value phrases at a counter, not conversation. This is not an ISL translator.
- **No facial expressions.** Only body and hand keypoints are used. ISL signs whose meaning depends on facial expression are out of scope for v1.
- **Fixed camera required.** Handheld use breaks two-handed signs. The app assumes a device on a stand facing the signer.
- **Webcam frame rate.** On my laptop the webcam delivers 15 FPS, which caps live keypoint extraction at 15 FPS (2026-10-22).
