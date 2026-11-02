# Limitations

Updated as the project grows. Honest list, not a disclaimer.

- **Not validated with deaf users.** I don't have access to deaf users or schools. The closest proxy is testing on held-out recording sessions of INCLUDE, which was signed by students of a school for the deaf. Real-world usefulness is unproven.
- **Not a guaranteed signer-independent result.** INCLUDE publishes no signer IDs. The headline numbers hold out whole recording sessions, but the same person may have recorded several sessions.
- **No live accuracy yet.** All numbers come from INCLUDE videos. A new person on a laptop webcam (different camera, room, signing style) has not been measured, and accuracy will likely be lower.
- **Small vocabulary.** 29 signs (84% on held-out sessions). That covers short, high-value phrases at a counter, not conversation. This is not an ISL translator.
- **Some signs look alike as keypoints.** "good" and "office" were confused ~29 times out of 41 clips, so "office" was dropped from the vocabulary; "I" and "you" (pointing, differs mainly in depth) are still confused ~13 times. Keypoints lose fine finger and palm details and depth.
- **Left-handed signers: handled, but only tested in simulation.** The live app detects a left-handed user over their first ~5–10 signs (or via a manual switch) and mirrors their input. Tested by mirroring INCLUDE clips, which assumes left-handed signing is the exact mirror image of right-handed signing; no real left-handed signer has been tested. The first few signs may be misread before the switch.
- **No facial expressions.** Only body and hand keypoints are used. ISL signs whose meaning depends on facial expression are out of scope.
- **Fixed camera required.** Handheld use breaks two-handed signs. The app assumes a device on a stand facing the signer.
- **Regional variation.** ISL varies across India; INCLUDE was recorded in Chennai and may not match signing elsewhere (e.g. Gwalior).
- **Webcam frame rate.** On my laptop the webcam delivers 15 FPS, which caps live keypoint extraction at 15 FPS (2026-10-22).
