import os

# A global TensorFlow/Keras 3 install breaks `transformers` imports; this project only uses PyTorch.
os.environ.setdefault("USE_TF", "0")
