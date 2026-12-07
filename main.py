import pickle
import re
import tkinter as tk
from collections import deque
from decimal import Decimal, DecimalException
from functools import lru_cache
from math import ceil, floor
from pathlib import Path
from tkinter import ttk

import numpy as np
import pandas as pd
from scipy import ndimage


MODEL_SIZE = 28
PIXELS_PER_CELL = 8
CANVAS_HEIGHT = MODEL_SIZE * PIXELS_PER_CELL
CANVAS_WIDTH = 1280
BRUSH_EDGE_WIDTH = 2.0
SYMBOL_EXTENT = 20
BACKGROUND = "#101820"
PANEL = "#192632"
TRACK = "#283B4B"
TEXT = "#F2F7FC"
MUTED = "#ADC1D3"
ACCENT = "#7DE1BE"
SYMBOL_TEXT = {"add": "+", "dec": ".", "div": "/", "eq": "=", "mul": "*", "sub": "-"}
TEXT_SYMBOL = {symbol: label for label, symbol in SYMBOL_TEXT.items()}
NUMBER_PATTERN = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
FIRST_NUMBER = re.compile(NUMBER_PATTERN)
NEXT_NUMBER = re.compile(rf"([+*/-])({NUMBER_PATTERN})")


def configure_theme(root):
    root.configure(background=BACKGROUND)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TFrame", background=BACKGROUND)
    style.configure("Panel.TFrame", background=PANEL)
    style.configure("TLabel", background=PANEL, foreground=TEXT, font=("Segoe UI", 10))
    style.configure("Title.TLabel", background=BACKGROUND, font=("Segoe UI", 22, "bold"))
    style.configure("Heading.TLabel", font=("Segoe UI", 12, "bold"))
    style.configure("Muted.TLabel", foreground=MUTED)
    style.configure("Winner.TLabel", foreground=ACCENT, font=("Segoe UI", 10, "bold"))
    style.configure(
        "TButton", font=("Segoe UI", 10), padding=(9, 6), borderwidth=0, width=7,
        background=TRACK, foreground=TEXT, focuscolor=ACCENT,
    )
    style.map(
        "TButton", background=[("pressed", PANEL), ("active", "#355065")],
        foreground=[("disabled", MUTED)],
    )
    style.configure("Primary.TButton", background=ACCENT, foreground=BACKGROUND)
    style.map(
        "Primary.TButton", background=[("pressed", "#64C9A6"), ("active", "#A1EFD5")],
    )
    style.configure(
        "Eraser.Toolbutton", font=("Segoe UI", 10), padding=(9, 6), borderwidth=0,
        background=TRACK, foreground=TEXT, focuscolor=ACCENT,
    )
    style.map(
        "Eraser.Toolbutton",
        background=[("selected", ACCENT), ("active", "#355065")],
        foreground=[("selected", BACKGROUND)],
    )
    style.configure("TSeparator", background=TRACK)
    style.configure(
        "Horizontal.TProgressbar", background="#589DC0", troughcolor=TRACK,
        borderwidth=0, thickness=8, lightcolor="#589DC0", darkcolor="#589DC0",
    )
    style.configure(
        "Winner.Horizontal.TProgressbar", background=ACCENT,
        lightcolor=ACCENT, darkcolor=ACCENT,
    )


def to_uint8(pixels):
    return np.rint(pixels * 255.0).astype(np.uint8)


def update_photo(photo, pixels):
    height, width = pixels.shape
    header = f"P5\n{width} {height}\n255\n".encode("ascii")
    photo.configure(data=header + (255 - to_uint8(pixels)).tobytes(), format="PPM")


def downsample_canvas(pixels):
    """Центрирует рисунок по горизонтали и усредняет его до 28×28."""
    columns = np.flatnonzero(pixels.any(axis=0))
    if not columns.size:
        return np.zeros((MODEL_SIZE, MODEL_SIZE), dtype=pixels.dtype)

    ink = pixels[:, columns[0]:columns[-1] + 1]
    height, width = ink.shape
    block_size = ceil(max(height, width) / MODEL_SIZE)
    side = MODEL_SIZE * block_size
    square = np.zeros((side, side), dtype=pixels.dtype)
    top = (side - height) // 2
    left = (side - width) // 2
    square[top:top + height, left:left + width] = ink
    return square.reshape(MODEL_SIZE, block_size, MODEL_SIZE, block_size).mean(axis=(1, 3))


def crop_ink(pixels):
    rows, cols = np.nonzero(pixels)
    if not rows.size:
        return pixels[:0, :0]
    return pixels[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def stroke_radius(pixels):
    foreground = np.pad(pixels > 0.5, 1)
    distances = ndimage.distance_transform_edt(foreground)[1:-1, 1:-1]
    ridge = (distances > 0) & (distances == ndimage.maximum_filter(distances, size=3))
    return float(np.median(distances[ridge])) if ridge.any() else 0


def resize_glyph(pixels, scale, *, order=1):
    zoom = [max(1, floor(length * scale)) / length for length in pixels.shape]
    return ndimage.zoom(pixels, zoom, order=order)


def sharpen_glyph(pixels):
    """Сужает переход на границе штриха до ширины сглаживания кисти."""
    padded = np.pad(pixels, 2)
    dy, dx = np.gradient(padded)
    transition = np.maximum(np.hypot(dx, dy) * BRUSH_EDGE_WIDTH, 1e-6)
    coverage = np.clip(0.5 + (padded - 0.5) / transition, 0, 1)
    ink = crop_ink(coverage)
    return ink if ink.size else pixels


def prepare_symbol(pixels):
    """Приводит размер и толщину рукописного знака к формату модели."""
    ink = crop_ink(pixels)
    span = max(ink.shape)
    if not span or (span <= 64 and min(ink.shape) >= 0.6 * span):
        # У мелких компактных знаков сохраняем масштаб и положение по высоте.
        return downsample_canvas(pixels)

    radius = min(12, int(stroke_radius(ink) / 2))
    if radius:
        thinner = crop_ink(ndimage.minimum_filter(ink, size=2 * radius + 1, mode="constant"))
        if thinner.size:
            ink = thinner

    scale = SYMBOL_EXTENT / max(ink.shape)
    if scale < 1:
        ink = ndimage.uniform_filter(ink, size=int(1 / scale), mode="constant")
    zoom = [max(1, round(length * scale)) / length for length in ink.shape]
    resized = ndimage.zoom(ink, zoom, order=1)
    height, width = resized.shape
    result = np.zeros((MODEL_SIZE, MODEL_SIZE))
    top, left = (MODEL_SIZE - height) // 2, (MODEL_SIZE - width) // 2
    result[top:top + height, left:left + width] = np.clip(resized, 0, 1)
    return result


def calculate(expression):
    """Вычисляет выражение с обычным приоритетом четырёх операций."""
    expression = expression.removesuffix("=")
    first = FIRST_NUMBER.match(expression)
    if first is None:
        raise ValueError("Check the recognized expression.")

    total = Decimal(0)
    term = Decimal(first[0])
    position = first.end()
    while position < len(expression):
        match = NEXT_NUMBER.match(expression, position)
        if match is None:
            raise ValueError("Check the recognized expression.")
        operator, number = match.groups()
        value = Decimal(number)
        if operator in "+-":
            total += term
            term = value if operator == "+" else value.copy_negate()
        elif operator == "*":
            term *= value
        else:
            if value.is_zero():
                raise ValueError("Cannot divide by zero.")
            term /= value
        position = match.end()

    answer = format(total + term, "f")
    return answer.rstrip("0").rstrip(".") if "." in answer else answer


@lru_cache(maxsize=1)
def load_model(path=Path(__file__).with_name("random_forest.pkl")):
    """Загружает сохранённую модель и переиспользует её при следующих вызовах."""
    with open(path, "rb") as model_file:
        return pickle.load(model_file)


def predict(pixels, *, all_classes=False, symbol_index=None):
    """Распознаёт рисунок 28×28 или вырезанный с холста символ."""
    pixels = np.asarray(pixels)
    is_canvas_symbol = pixels.ndim == 2 and pixels.shape[0] == CANVAS_HEIGHT
    if pixels.dtype.kind not in "buif" or (
        pixels.shape != (MODEL_SIZE, MODEL_SIZE) and not is_canvas_symbol
    ):
        raise ValueError("Expected a numeric symbol image.")
    if not ((pixels >= 0) & (pixels <= 1)).all():
        raise ValueError("Pixel intensities must be between 0 and 1.")
    if not pixels.any():
        raise ValueError("Draw a symbol first.")

    if is_canvas_symbol:
        pixels = prepare_symbol(pixels)

    model = load_model()
    intensities = to_uint8(pixels).reshape(1, MODEL_SIZE ** 2)
    sample = pd.DataFrame(intensities, columns=model.feature_names_in_)
    if symbol_index is not None:
        print(f"Symbol {symbol_index}: image {pixels.shape}, model input {sample.shape}")
    probabilities = model.predict_proba(sample)[0]
    if not all_classes:
        return str(model.classes_[probabilities.argmax()])
    return sorted(
        ((str(label), probability) for label, probability in zip(model.classes_, probabilities)),
        key=lambda item: item[1],
        reverse=True,
    )


def predict_probabilities(pixels):
    """Возвращает метки и вероятности в порядке убывания вероятности."""
    return predict(pixels, all_classes=True)


class PixelEditor:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("VisionCalc")
        configure_theme(self.root)

        self.pixels = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH), dtype=float)
        self.previous_point = None
        self.history = deque(maxlen=12)
        self.symbol_templates = pd.read_csv(
            Path(__file__).with_name("symbol_templates.csv"),
            dtype={"Target": str},
            index_col="Target",
        )

        layout = ttk.Frame(self.root, padding=18)
        layout.pack(fill=tk.BOTH, expand=True)
        ttk.Label(layout, text="VisionCalc", style="Title.TLabel").pack(anchor=tk.W, pady=(0, 12))
        workspace = ttk.Frame(layout)
        workspace.pack(fill=tk.BOTH, expand=True)
        editor = ttk.Frame(workspace, style="Panel.TFrame", padding=12)
        editor.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Label(editor, text="Drawing", style="Heading.TLabel").pack(anchor=tk.W, pady=(0, 8))

        viewport_width = min(1000, max(460, self.root.winfo_screenwidth() - 380))
        self.canvas = tk.Canvas(
            editor, width=viewport_width, height=CANVAS_HEIGHT, bg="white",
            highlightthickness=0, scrollregion=(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT),
        )
        self.canvas.pack(fill=tk.X)
        scrollbar = ttk.Scrollbar(editor, orient=tk.HORIZONTAL, command=self.canvas.xview)
        scrollbar.pack(fill=tk.X, pady=(4, 0))
        self.canvas.configure(xscrollcommand=scrollbar.set)
        self.canvas_photo = tk.PhotoImage(master=self.root)
        self.canvas.create_image(0, 0, image=self.canvas_photo, anchor=tk.NW)

        self.brush_width = tk.Scale(
            editor, from_=1, to=8, resolution=0.2, orient=tk.HORIZONTAL,
            label="Brush width (28×28 px)", length=CANVAS_HEIGHT,
            background=PANEL, foreground=TEXT, troughcolor=TRACK,
            activebackground=ACCENT, highlightthickness=0, font=("Segoe UI", 10),
        )
        self.brush_width.set(2.2)
        self.brush_width.pack(pady=(8, 10))

        toolbar = ttk.Frame(editor, style="Panel.TFrame")
        toolbar.pack(fill=tk.X)
        ttk.Button(toolbar, text="Predict", style="Primary.TButton",
                   command=self.predict_expression).pack(side=tk.LEFT, padx=(0, 6))
        self.undo_button = ttk.Button(toolbar, text="Undo", command=self.undo, state=tk.DISABLED)
        self.undo_button.pack(side=tk.LEFT, padx=(0, 6))
        self.eraser_enabled = tk.BooleanVar(master=self.root)
        ttk.Checkbutton(
            toolbar, text="Eraser", variable=self.eraser_enabled, style="Eraser.Toolbutton",
        ).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(toolbar, text="Clear", command=self.clear).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Print", command=self.print_predictions).pack(side=tk.RIGHT)

        self.expression_photo = tk.PhotoImage(master=self.root)

        results = ttk.Frame(workspace, style="Panel.TFrame", padding=12)
        results.pack(side=tk.RIGHT, before=editor, fill=tk.Y, padx=(12, 0))
        ttk.Label(results, text="Predictions", style="Heading.TLabel").pack(anchor=tk.W)
        self.result = tk.StringVar(value="Draw an expression, then select Predict.")
        self.result_label = ttk.Label(
            results, textvariable=self.result, style="Muted.TLabel", width=33, wraplength=238,
        )
        self.result_label.pack(anchor=tk.W, pady=(4, 8))
        self.symbol_selector = ttk.Combobox(results, width=20, state="disabled")
        self.symbol_selector.pack(fill=tk.X, pady=(0, 8))
        self.symbol_selector.bind("<<ComboboxSelected>>", self.show_symbol_probabilities)
        ttk.Label(results, text="Correct symbol", style="Muted.TLabel").pack(anchor=tk.W)
        self.correction_selector = ttk.Combobox(results, width=20, state="disabled")
        self.correction_selector.pack(fill=tk.X, pady=(2, 8))
        self.correction_selector.bind("<<ComboboxSelected>>", self.correct_symbol)
        self.symbol_predictions = []
        self.recognized_labels = []
        self.symbol_bounds = []

        self.probability_table = ttk.Frame(results, style="Panel.TFrame")
        self.probability_table.pack(fill=tk.X)
        self.probability_table.columnconfigure(1, minsize=120, weight=1)
        ttk.Label(self.probability_table, text="Class", width=6, style="Muted.TLabel").grid(
            row=0, column=0, sticky=tk.W,
        )
        ttk.Label(self.probability_table, text="Probability", style="Muted.TLabel").grid(
            row=0, column=1, columnspan=2, sticky=tk.W,
        )
        ttk.Separator(self.probability_table).grid(
            row=1, column=0, columnspan=3, sticky=tk.EW, pady=(4, 3),
        )

        # Привязка событий мыши
        self.canvas.bind("<ButtonPress-1>", self.start_stroke)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.end_stroke)
        self.root.bind("<Control-z>", lambda _event: self.undo())
        self.root.bind("<Escape>", lambda _event: self.hide_answer())

        update_photo(self.canvas_photo, self.pixels)

    def start_stroke(self, event):
        x = self.canvas.canvasx(event.x)
        if not 0 <= x < CANVAS_WIDTH:
            self.hide_answer()
            return
        self.stroke_base = self.pixels.copy()
        self.stroke_erases = self.eraser_enabled.get()
        self.previous_point = (x, event.y)
        self.draw(event)
        self.clear_prediction()

    def draw(self, event):
        """Рисует или стирает непрерывный штрих со сглаженными краями."""
        if self.previous_point is None:
            return
        x0, y0 = self.previous_point
        x1, y1 = self.canvas.canvasx(event.x), event.y
        self.previous_point = (x1, y1)

        radius = self.brush_width.get() * PIXELS_PER_CELL / 2
        # Сглаживание занимает два пикселя холста при любой толщине кисти.
        reach = radius + BRUSH_EDGE_WIDTH / 2
        left = max(0, floor(min(x0, x1) - reach))
        right = min(CANVAS_WIDTH, ceil(max(x0, x1) + reach))
        top = max(0, floor(min(y0, y1) - reach))
        bottom = min(CANVAS_HEIGHT, ceil(max(y0, y1) + reach))
        if left >= right or top >= bottom:
            return

        # Расстояние от центра каждого пикселя до ближайшей точки отрезка.
        rows, cols = np.ogrid[top:bottom, left:right]
        rx, ry = cols + 0.5 - x0, rows + 0.5 - y0
        dx, dy = x1 - x0, y1 - y0
        length_squared = dx * dx + dy * dy
        t = np.clip((rx * dx + ry * dy) / length_squared, 0, 1) if length_squared else 0
        distance = np.hypot(rx - t * dx, ry - t * dy)
        coverage = np.clip((reach - distance) / BRUSH_EDGE_WIDTH, 0, 1)

        # Накладываем штрих на исходный снимок, независимо от частоты событий мыши.
        region = np.s_[top:bottom, left:right]
        base = self.stroke_base[region]
        target = self.pixels[region]
        if self.stroke_erases:
            np.minimum(target, base * (1 - coverage), out=target)
        else:
            np.maximum(target, base + (1 - base) * coverage, out=target)
        update_photo(self.canvas_photo, self.pixels)

    def end_stroke(self, event):
        if self.previous_point is None:
            return
        self.draw(event)
        self.previous_point = None
        self.canvas.configure(scrollregion=(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT))
        if not np.array_equal(self.pixels, self.stroke_base):
            self.history.append(self.stroke_base)
            self.undo_button.state(["!disabled"])

    def undo(self):
        if self.previous_point is None and self.history:
            np.copyto(self.pixels, self.history.pop())
            if not self.history:
                self.undo_button.state(["disabled"])
            update_photo(self.canvas_photo, self.pixels)
            self.clear_prediction()

    def clear(self):
        """Очистка холста и массива"""
        if self.pixels.any():
            self.history.append(self.pixels.copy())
            self.undo_button.state(["!disabled"])
        self.pixels.fill(0)
        self.previous_point = None
        update_photo(self.canvas_photo, self.pixels)
        self.clear_prediction()

    def clear_prediction(self):
        self.canvas.delete("symbol_boundary")
        self.hide_answer()
        self.symbol_predictions = []
        self.recognized_labels = []
        self.symbol_bounds = []
        self.symbol_selector.configure(values=(), state="disabled")
        self.symbol_selector.set("")
        self.correction_selector.configure(values=(), state="disabled")
        self.correction_selector.set("")
        self.result.set("Ready to predict." if self.pixels.any()
                        else "Draw an expression, then select Predict.")
        self.result_label.configure(style="Muted.TLabel")
        self.clear_probability_rows()

    def hide_answer(self):
        self.canvas.delete("expression_result")
        if self.previous_point is None:
            self.canvas.configure(scrollregion=(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT))

    def clear_probability_rows(self):
        for widget in self.probability_table.grid_slaves():
            if widget.grid_info()["row"] >= 2:
                widget.destroy()

    def predict_expression(self):
        self.clear_prediction()
        # Переходы между пустыми и занятыми столбцами дают пары [левая, правая).
        occupied = self.pixels.any(axis=0)
        edges = np.flatnonzero(np.diff(occupied, prepend=False, append=False))
        bounds = edges.reshape(-1, 2)
        if not len(bounds):
            return

        for index, (left, right) in enumerate(bounds):
            for boundary in (left, right):
                # Крайние линии целиком остаются внутри холста.
                x = min(max(int(boundary), 1), CANVAS_WIDTH - 1)
                self.canvas.create_line(
                    x, 0, x, CANVAS_HEIGHT, fill="#087D66", width=2, dash=(6, 4),
                    tags=("symbol_boundary", f"symbol_{index}"),
                )
        try:
            self.symbol_predictions = [
                predict(self.pixels[:, left:right], all_classes=True, symbol_index=index)
                for index, (left, right) in enumerate(bounds, 1)
            ]
        except (OSError, ValueError) as error:
            self.result.set(str(error))
            return

        self.symbol_bounds = bounds
        self.recognized_labels = [predictions[0][0] for predictions in self.symbol_predictions]
        self.update_symbols(selected_index=0)

    def update_symbols(self, selected_index):
        symbols = [SYMBOL_TEXT.get(label, label) for label in self.recognized_labels]
        self.symbol_selector.configure(
            values=[f"Symbol {index} · {symbol}" for index, symbol in enumerate(symbols, 1)],
            state="readonly",
        )
        self.symbol_selector.current(selected_index)
        self.show_symbol_probabilities()

        self.hide_answer()
        self.result_label.configure(style="Muted.TLabel")
        expression = "".join(symbols)
        try:
            answer = calculate(expression)
        except ValueError as error:
            self.result.set(f"{expression}\n{error}")
        except DecimalException:
            self.result.set(f"{expression}\nCalculation is out of range.")
        else:
            suffix = answer if expression.endswith("=") else f"={answer}"
            self.draw_answer(suffix, self.symbol_bounds, symbols)
            self.result.set(f"{expression.removesuffix('=')} = {answer}")
            self.result_label.configure(style="Winner.TLabel")

    def correct_symbol(self, _event=None):
        index = self.symbol_selector.current()
        choice = self.correction_selector.current()
        if index >= 0 and choice >= 0:
            self.recognized_labels[index] = self.symbol_predictions[index][choice][0]
            self.update_symbols(selected_index=index)

    def match_template(self, character, digit_height, radius):
        label = TEXT_SYMBOL.get(character, character)
        template = self.symbol_templates.loc[label].to_numpy(dtype=float).reshape(MODEL_SIZE, MODEL_SIZE)
        glyph = crop_ink(template / 255)
        if character == ".":
            scale = max(2, 2 * radius) / max(glyph.shape)
        elif character in "=-":
            scale = 0.55 * digit_height / glyph.shape[1]
        else:
            scale = digit_height / glyph.shape[0]
        glyph = np.clip(resize_glyph(np.pad(glyph, 1), scale, order=3), 0, 1)
        glyph = sharpen_glyph(glyph)
        current_radius = stroke_radius(glyph)
        change = max(-int(current_radius / 2), round(radius - current_radius))
        if change:
            ys, xs = np.ogrid[-abs(change):abs(change) + 1, -abs(change):abs(change) + 1]
            footprint = xs ** 2 + ys ** 2 <= change ** 2
            if change > 0:
                glyph = ndimage.maximum_filter(np.pad(glyph, change), footprint=footprint)
            else:
                thinner = crop_ink(ndimage.minimum_filter(glyph, footprint=footprint, mode="constant"))
                if thinner.size:
                    glyph = thinner
        return glyph

    def draw_answer(self, suffix, bounds, symbols):
        written = {}
        digit_heights = []
        digit_baselines = []
        digit_radii = []
        for character, (left, right) in zip(symbols, bounds):
            segment = self.pixels[:, left:right]
            glyph = crop_ink(segment)
            written[character] = glyph
            if character.isdigit():
                digit_heights.append(glyph.shape[0])
                digit_baselines.append(np.flatnonzero(segment.any(axis=1))[-1] + 1)
                digit_radii.append(stroke_radius(glyph))

        digit_height = float(np.median(digit_heights))
        baseline = int(np.median(digit_baselines))
        radius = float(np.median(digit_radii))
        gap = max(3, round(radius))
        x = int(bounds[-1, 1]) + max(8, 2 * gap)
        glyphs = [
            written[character] if character in written else self.match_template(character, digit_height, radius)
            for character in suffix
        ]
        scale = min(1, CANVAS_HEIGHT / max(glyph.shape[0] for glyph in glyphs))
        if scale < 1:
            glyphs = [sharpen_glyph(resize_glyph(glyph, scale)) for glyph in glyphs]
            gap = max(1, floor(gap * scale))

        answer_width = sum(glyph.shape[1] for glyph in glyphs) + gap * (len(glyphs) - 1)
        answer_pixels = np.zeros((CANVAS_HEIGHT, answer_width))
        column = 0
        for character, glyph in zip(suffix, glyphs):
            height, width = glyph.shape
            top = baseline - height
            if character in "=-":
                top = round(baseline - (digit_height * scale + height) / 2)
            top = max(0, min(top, CANVAS_HEIGHT - height))
            answer_pixels[top:top + height, column:column + width] = glyph
            column += width + gap

        update_photo(self.expression_photo, answer_pixels)
        self.canvas.create_image(x, 0, image=self.expression_photo, anchor=tk.NW,
                                 tags=("expression_result",))
        right_edge = x + answer_width + 12
        scroll_width = max(CANVAS_WIDTH, right_edge)
        self.canvas.configure(scrollregion=(0, 0, scroll_width, CANVAS_HEIGHT))
        viewport_width = self.canvas.winfo_width()
        if right_edge > self.canvas.canvasx(viewport_width):
            self.canvas.xview_moveto(max(0, right_edge - viewport_width) / scroll_width)

    def show_symbol_probabilities(self, _event=None):
        self.clear_probability_rows()
        index = self.symbol_selector.current()
        if index < 0:
            return
        self.canvas.itemconfigure("symbol_boundary", fill="#087D66")
        self.canvas.itemconfigure(f"symbol_{index}", fill="#345BD1")
        predictions = self.symbol_predictions[index]
        selected = self.recognized_labels[index]
        self.correction_selector.configure(
            values=[f"{SYMBOL_TEXT.get(label, label)} · {probability:.2%}"
                    for label, probability in predictions],
            state="readonly",
        )
        self.correction_selector.current(next(i for i, (label, _) in enumerate(predictions)
                                             if label == selected))
        for row, (label, probability) in enumerate(predictions, start=2):
            label_style = "Winner.TLabel" if label == selected else "TLabel"
            bar_style = "Winner.Horizontal.TProgressbar" if label == selected else "Horizontal.TProgressbar"
            ttk.Label(self.probability_table, text=label, style=label_style).grid(
                row=row, column=0, sticky=tk.W, pady=3,
            )
            ttk.Progressbar(
                self.probability_table, maximum=100, value=probability * 100,
                style=bar_style,
            ).grid(row=row, column=1, sticky=tk.EW)
            ttk.Label(
                self.probability_table, text=f"{probability:.2%}", width=8, anchor=tk.E,
                style=label_style,
            ).grid(row=row, column=2, sticky=tk.E)

    def print_predictions(self):
        if not self.symbol_predictions:
            self.predict_expression()
        for index, predictions in enumerate(self.symbol_predictions, 1):
            print(f"Symbol {index}")
            for label, probability in predictions:
                print(f"{label}: {probability:.2%}")


if __name__ == "__main__":
    app = PixelEditor()
    app.root.mainloop()
