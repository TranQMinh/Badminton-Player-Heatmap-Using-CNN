# Decision log

Prepared for: **Trần Quang Minh – Meloncheo**

Add a row whenever something is decided or changed.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-22 | Remove YOLO from the running program and train our own model to find the feet (FootNet) | The assignment does not allow a ready-made model to produce the result |
| 2026-12-22 | Add a model that finds the court by itself (CourtNet) | The program must run without any mouse clicks |
| 2026-12-23 | Two models, two label sets, one shared list of splits | Keeps the same video from being in both train and test |
| 2026-12-23 | The models must work on any court color | The court color of the grading video is unknown |
| 2026-12-23 | Count rally play only, singles only, 16:9 frames | Scope of the assignment |
| 2026-12-23 | Make it work well first, optimize for 24 FPS later | Without a working model we do not know which part needs optimizing |
| 2026-12-23 | The baseline is a plain CNN, U-Net is compared later | We have studied it, so it is easy to explain |
| 2026-12-24 | Build CourtNet first, and train on original images before augmented ones | Gives a reference for how much augmentation helps |
| 2026-12-24 | Try models in notebooks, in separate court and foot folders | The two models are independent, and every trial keeps its own record |
| 2026-12-24 | White window: 16:9 video, an arrow with the FPS, and a heatmap whose background has the court color. Only the near half is shown by default, with a list to choose Our side, Opponent or Both | Simple, and easy to compare the heatmap with the video |
| 2026-12-24 | Any tool may be used to make data, including pretrained models | Only the models and the running program must be trained by us |
| 2026-12-24 | Foot labels: one point per foot, the midpoint is computed in code. FootNet outputs 8 numbers | Labels mark something that is really visible. With the feet wide apart, the midpoint falls on empty floor |
| 2026-12-24 | Foot labels in all three splits are made by a model and checked by eye | There is not enough time to label by hand. In return, the test error measures the distance to machine labels |
