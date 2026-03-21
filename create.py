import os
import struct
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageDraw
import numpy as np

CANVAS_SIZE = 280
MNIST_SIZE = 28
BRUSH_RADIUS = 8
OUTPUT_DIR = "output_pngs"
IDX3_FILENAME = "custom-images-idx3-ubyte"
IDX1_FILENAME = "custom-labels-idx1-ubyte"


class DrawApp:
    def __init__(self):
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        self.root = tk.Tk()
        self.root.title("MNIST Digit Drawer")

        self.saved_images = []   # list of np.uint8 arrays, shape (28, 28)
        self.saved_labels = []   # list of ints 0..9
        self.image_counter = 0

        self.canvas = tk.Canvas(
            self.root,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="black"
        )
        self.canvas.pack(padx=10, pady=10)

        controls = tk.Frame(self.root)
        controls.pack(pady=5)

        tk.Label(controls, text="Label (0-9):").grid(row=0, column=0, padx=5)

        self.label_var = tk.StringVar(value="0")
        self.label_entry = tk.Entry(controls, textvariable=self.label_var, width=5)
        self.label_entry.grid(row=0, column=1, padx=5)

        self.save_button = tk.Button(
            controls,
            text="Save PNG",
            command=self.save_current_image
        )
        self.save_button.grid(row=0, column=2, padx=5)

        self.export_button = tk.Button(
            controls,
            text="Export IDX",
            command=self.export_idx_files
        )
        self.export_button.grid(row=0, column=3, padx=5)

        self.clear_button = tk.Button(
            controls,
            text="Clear",
            command=self.clear
        )
        self.clear_button.grid(row=0, column=4, padx=5)

        self.status_var = tk.StringVar(value="Saved images: 0")
        self.status_label = tk.Label(self.root, textvariable=self.status_var)
        self.status_label.pack(pady=5)

        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonPress-1>", self.start_stroke)
        self.canvas.bind("<ButtonRelease-1>", self.end_stroke)

        self.last_x = None
        self.last_y = None

        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw_ctx = ImageDraw.Draw(self.image)

    def start_stroke(self, event):
        self.last_x = event.x
        self.last_y = event.y

    def end_stroke(self, event):
        self.last_x = None
        self.last_y = None

    def draw(self, event):
        x, y = event.x, event.y

        if self.last_x is None or self.last_y is None:
            self.last_x, self.last_y = x, y

        self.canvas.create_line(
            self.last_x, self.last_y, x, y,
            fill="white",
            width=BRUSH_RADIUS * 2,
            capstyle=tk.ROUND,
            smooth=True
        )

        self.draw_ctx.line(
            [self.last_x, self.last_y, x, y],
            fill=255,
            width=BRUSH_RADIUS * 2
        )

        # round out line ends a bit
        r = BRUSH_RADIUS
        self.draw_ctx.ellipse([x - r, y - r, x + r, y + r], fill=255)

        self.last_x, self.last_y = x, y

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw_ctx = ImageDraw.Draw(self.image)
        self.last_x = None
        self.last_y = None

    def get_label(self):
        label_text = self.label_var.get().strip()
        if not label_text.isdigit():
            raise ValueError("Label must be a digit from 0 to 9.")

        label = int(label_text)
        if label < 0 or label > 9:
            raise ValueError("Label must be in the range 0..9.")

        return label

    def preprocess_to_28x28(self):
        img28 = self.image.resize((MNIST_SIZE, MNIST_SIZE), Image.Resampling.LANCZOS)
        arr = np.array(img28, dtype=np.uint8)

        # MNIST convention is white digit on black background.
        # This already matches that convention, so no inversion is applied.

        return arr

    def save_current_image(self):
        try:
            label = self.get_label()
        except ValueError as e:
            messagebox.showerror("Invalid label", str(e))
            return

        arr = self.preprocess_to_28x28()

        filename = f"img_{self.image_counter:05d}_label_{label}.png"
        filepath = os.path.join(OUTPUT_DIR, filename)

        Image.fromarray(arr, mode="L").save(filepath)

        self.saved_images.append(arr.copy())
        self.saved_labels.append(label)
        self.image_counter += 1

        self.status_var.set(f"Saved images: {len(self.saved_images)}")
        print(f"Saved PNG: {filepath}")

        self.clear()

    def export_idx_files(self):
        if len(self.saved_images) == 0:
            messagebox.showwarning("No images", "No saved images to export.")
            return

        images = np.stack(self.saved_images, axis=0).astype(np.uint8)
        labels = np.array(self.saved_labels, dtype=np.uint8)

        self.write_idx3(images, IDX3_FILENAME)
        self.write_idx1(labels, IDX1_FILENAME)

        msg = (
            f"Exported {len(images)} images to:\n"
            f"  {IDX3_FILENAME}\n"
            f"And labels to:\n"
            f"  {IDX1_FILENAME}"
        )
        print(msg)
        messagebox.showinfo("Export complete", msg)

    @staticmethod
    def write_idx3(images, filename):
        """
        images: numpy array of shape (N, 28, 28), dtype uint8
        MNIST idx3 format:
          magic number = 2051
          number of images
          number of rows = 28
          number of cols = 28
          then raw bytes
        """
        if images.ndim != 3 or images.shape[1:] != (28, 28):
            raise ValueError("images must have shape (N, 28, 28)")
        if images.dtype != np.uint8:
            raise ValueError("images must be uint8")

        with open(filename, "wb") as f:
            f.write(struct.pack(">IIII", 2051, images.shape[0], 28, 28))
            f.write(images.tobytes())

    @staticmethod
    def write_idx1(labels, filename):
        """
        labels: numpy array of shape (N,), dtype uint8
        MNIST idx1 format:
          magic number = 2049
          number of labels
          then raw bytes
        """
        if labels.ndim != 1:
            raise ValueError("labels must have shape (N,)")
        if labels.dtype != np.uint8:
            raise ValueError("labels must be uint8")

        with open(filename, "wb") as f:
            f.write(struct.pack(">II", 2049, labels.shape[0]))
            f.write(labels.tobytes())

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    DrawApp().run()