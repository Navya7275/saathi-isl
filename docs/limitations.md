# Limitations

Updated as the project grows. Honest list, not a disclaimer.

- **Not validated with deaf users.** I don't have access to deaf users or schools. The closest proxy is testing on held-out recording sessions of INCLUDE, which was signed by students of a school for the deaf. Real-world usefulness is unproven.
- **Not a guaranteed signer-independent result.** INCLUDE publishes no signer IDs. The headline numbers hold out whole recording sessions, but the same person may have recorded several sessions.
- **No live accuracy yet.** All numbers come from INCLUDE videos. A new person on a laptop webcam (different camera, room, signing style) has not been measured, and accuracy will likely be lower.
- **Small vocabulary.** 30 signs (79% on held-out sessions). That covers short, high-value phrases at a counter, not conversation. This is not an ISL translator.
- **Some signs look alike as keypoints.** "good" and "office" are confused ~29 times out of 41 clips; "I" and "you" (pointing, differs mainly in depth) ~13 times. Keypoints lose fine finger and palm details and depth.
- **Left-handed signers.** Mirroring augmentation hurt accuracy and is off, so the model is trained on right-handed signing only. Handedness canonicalisation (flip left-handed input before the model) is planned, not built.
- **No facial expressions.** Only body and hand keypoints are used. ISL signs whose meaning depends on facial expression are out of scope.
- **Fixed camera required.** Handheld use breaks two-handed signs. The app assumes a device on a stand facing the signer.
- **Regional variation.** ISL varies across India; INCLUDE was recorded in Chennai and may not match signing elsewhere (e.g. Gwalior).
- **Webcam frame rate.** On my laptop the webcam delivers 15 FPS, which caps live keypoint extraction at 15 FPS (2026-10-22).
