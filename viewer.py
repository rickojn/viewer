import struct
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk


class MnistViewer:
    def __init__(self, root):
        self.root = root
        self.root.title("MNIST IDX Viewer")

        self.labels = None
        self.num_images = 0
        self.current_index = 0
        self.image_data = []
        self.photo = None

        top_frame = tk.Frame(root)
        top_frame.pack(pady=10)

        tk.Button(
            top_frame,
            text="Load Image IDX3 File",
            command=self.load_images
        ).grid(row=0, column=0, padx=5)

        tk.Button(
            top_frame,
            text="Load Label IDX1 File",
            command=self.load_labels
        ).grid(row=0, column=1, padx=5)

        info_frame = tk.Frame(root)
        info_frame.pack(pady=5)

        self.images_file_var = tk.StringVar(value="Images: none")
        self.labels_file_var = tk.StringVar(value="Labels: none")

        tk.Label(
            info_frame,
            textvariable=self.images_file_var,
            anchor="w",
            justify="left"
        ).pack()

        tk.Label(
            info_frame,
            textvariable=self.labels_file_var,
            anchor="w",
            justify="left"
        ).pack()

        self.canvas = tk.Canvas(root, width=280, height=280, bg="black")
        self.canvas.pack(pady=10)

        nav_frame = tk.Frame(root)
        nav_frame.pack(pady=5)

        tk.Button(nav_frame, text="Previous", command=self.prev_image).grid(row=0, column=0, padx=5)
        tk.Button(nav_frame, text="Next", command=self.next_image).grid(row=0, column=1, padx=5)

        jump_frame = tk.Frame(root)
        jump_frame.pack(pady=5)

        tk.Label(jump_frame, text="Jump to index:").grid(row=0, column=0, padx=5)

        self.jump_var = tk.StringVar()
        self.jump_entry = tk.Entry(jump_frame, textvariable=self.jump_var, width=10)
        self.jump_entry.grid(row=0, column=1, padx=5)

        tk.Button(jump_frame, text="Go", command=self.jump_to_index).grid(row=0, column=2, padx=5)

        self.jump_entry.bind("<Return>", lambda event: self.jump_to_index())

        self.index_var = tk.StringVar(value="Index: - / -")
        self.label_var = tk.StringVar(value="Label: -")

        tk.Label(root, textvariable=self.index_var).pack()
        tk.Label(root, textvariable=self.label_var).pack()

    def load_images(self):
        path = filedialog.askopenfilename(
            title="Select MNIST image file",
            filetypes=[
                ("IDX image files", "*idx3-ubyte *ubyte"),
                ("All files", "*.*")
            ]
        )

        if not path:
            return

        try:
            image_data, num_images, rows, cols = self.read_idx3_file(path)

            if rows != 28 or cols != 28:
                raise ValueError(f"Expected 28x28 images, found {rows}x{cols}")

            self.image_data = image_data
            self.num_images = num_images
            self.current_index = 0
            self.images_file_var.set(f"Images: {path}")

            if self.labels is not None and len(self.labels) != self.num_images:
                messagebox.showwarning(
                    "Label count mismatch",
                    f"Loaded {self.num_images} images but {len(self.labels)} labels. "
                    f"Labels will be ignored until you load a matching label file."
                )
                self.labels = None
                self.labels_file_var.set("Labels: none")

            self.show_image()

        except Exception as e:
            messagebox.showerror("Error loading image file", str(e))

    def load_labels(self):
        path = filedialog.askopenfilename(
            title="Select MNIST label file",
            filetypes=[
                ("IDX label files", "*idx1-ubyte *ubyte"),
                ("All files", "*.*")
            ]
        )

        if not path:
            return

        try:
            labels = self.read_idx1_file(path)

            if self.num_images > 0 and len(labels) != self.num_images:
                raise ValueError(
                    f"Label count ({len(labels)}) does not match image count ({self.num_images})."
                )

            self.labels = labels
            self.labels_file_var.set(f"Labels: {path}")
            self.show_image()

        except Exception as e:
            messagebox.showerror("Error loading label file", str(e))

    def read_idx3_file(self, path):
        with open(path, "rb") as f:
            header = f.read(16)
            if len(header) != 16:
                raise ValueError("File too short to contain valid IDX3 header.")

            magic, num_images, rows, cols = struct.unpack(">IIII", header)

            if magic != 2051:
                raise ValueError(f"Invalid IDX3 magic number: {magic} (expected 2051).")

            expected_bytes = num_images * rows * cols
            data = f.read()

            if len(data) != expected_bytes:
                raise ValueError(
                    f"Image data size mismatch. Expected {expected_bytes} bytes, found {len(data)}."
                )

            images = []
            image_size = rows * cols
            for i in range(num_images):
                start = i * image_size
                end = start + image_size
                images.append(data[start:end])

            return images, num_images, rows, cols

    def read_idx1_file(self, path):
        with open(path, "rb") as f:
            header = f.read(8)
            if len(header) != 8:
                raise ValueError("File too short to contain valid IDX1 header.")

            magic, num_labels = struct.unpack(">II", header)

            if magic != 2049:
                raise ValueError(f"Invalid IDX1 magic number: {magic} (expected 2049).")

            data = f.read()

            if len(data) != num_labels:
                raise ValueError(
                    f"Label data size mismatch. Expected {num_labels} bytes, found {len(data)}."
                )

            return list(data)

    def show_image(self):
        self.canvas.delete("all")

        if not self.image_data:
            self.index_var.set("Index: - / -")
            self.label_var.set("Label: -")
            return

        raw = self.image_data[self.current_index]

        img = Image.frombytes("L", (28, 28), raw)
        img = img.resize((280, 280), Image.Resampling.NEAREST)

        self.photo = ImageTk.PhotoImage(img)
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)

        self.index_var.set(f"Index: {self.current_index} / {self.num_images - 1}")

        if self.labels is not None:
            self.label_var.set(f"Label: {self.labels[self.current_index]}")
        else:
            self.label_var.set("Label: -")

        self.jump_var.set(str(self.current_index))

    def next_image(self):
        if not self.image_data:
            return
        if self.current_index < self.num_images - 1:
            self.current_index += 1
            self.show_image()

    def prev_image(self):
        if not self.image_data:
            return
        if self.current_index > 0:
            self.current_index -= 1
            self.show_image()

    def jump_to_index(self):
        if not self.image_data:
            messagebox.showwarning("No images loaded", "Load an IDX3 image file first.")
            return

        text = self.jump_var.get().strip()
        if not text:
            return

        try:
            idx = int(text)
        except ValueError:
            messagebox.showerror("Invalid index", "Index must be an integer.")
            return

        if idx < 0 or idx >= self.num_images:
            messagebox.showerror(
                "Index out of range",
                f"Index must be between 0 and {self.num_images - 1}."
            )
            return

        self.current_index = idx
        self.show_image()


if __name__ == "__main__":
    root = tk.Tk()
    app = MnistViewer(root)
    root.mainloop()