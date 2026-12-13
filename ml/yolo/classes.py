"""YOLO class names. Posture names match belim-core's `Label`, with `leaning_in` folded into
`forward_head` because a single front-camera photo cannot tell them apart without a baseline."""

POSTURES = ["good", "forward_head", "head_down", "side_lean"]
CLASSES = POSTURES + ["phone"]
