import numpy as np
import matplotlib.pyplot as plt
import struct

# ---------- MNIST LOADING HELPERS ----------

def load_idx_images(path):
    with open(path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(num, rows, cols)

def load_idx_labels(path):
    with open(path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        assert magic == 2049
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data

# ---------- LOAD DATA ----------

images = load_idx_images("t10k-images-idx3-ubyte")
labels = load_idx_labels("t10k-labels-idx1-ubyte")

index = 0

# ---------- MATPLOTLIB SETUP ----------

plt.ion()
fig, ax = plt.subplots()
img_plot = ax.imshow(images[index], cmap="gray")
title = ax.set_title(f"Index {index} — Label {labels[index]}")
plt.show()

# ---------- KEY HANDLER ----------

def on_key(event):
    global index
    if event.key == "right":
        index = (index + 1) % len(images)
    elif event.key == "left":
        index = (index - 1) % len(images)
    else:
        return

    img_plot.set_data(images[index])
    title.set_text(f"Index {index} — Label {labels[index]}")
    fig.canvas.draw_idle()

fig.canvas.mpl_connect("key_press_event", on_key)

# Keep the window alive
print("Use ← and → to browse MNIST digits.")
plt.ioff()
plt.show()
