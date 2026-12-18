"""Movie and trace widgets. SUNS arrays are indexed by frame, x, y."""
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PyQt5.QtWidgets import QWidget


def outlines(masks):
    """Build one outline per cell in image coordinates with exact pixel boundaries."""
    paths = []
    for mask in masks:
        path = QPainterPath()
        for x, y in zip(*np.where(np.diff(np.pad(mask, ((1, 1), (0, 0))), axis=0))):
            path.moveTo(x, y)
            path.lineTo(x, y + 1)
        for x, y in zip(*np.where(np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1))):
            path.moveTo(x, y)
            path.lineTo(x + 1, y)
        paths.append(path)
    return paths


class MoviePanel(QWidget):
    picked = pyqtSignal(int, int)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(220, 155)
        self.image = None
        self.message = "Open a SUNS recording to begin"
        self.paths = []
        self.selected = -1
        self.active = None

    def display(self, frame, levels, message="", active=None):
        self.message, self.active = message, active
        self.image = None
        if frame is not None:
            low, high = levels
            pixels = (frame.T.astype(float) - low) * (255 / max(high - low, 1e-8))
            pixels = np.ascontiguousarray(np.nan_to_num(pixels).clip(0, 255), dtype=np.uint8)
            h, w = pixels.shape
            self.image = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format_Grayscale8).copy()
        self.update()

    def bounds(self):
        w, h = self.image.width(), self.image.height()
        scale = min(self.width() / w, self.height() / h)
        return QRectF((self.width() - w * scale) / 2, (self.height() - h * scale) / 2,
                      w * scale, h * scale)

    def mousePressEvent(self, event):
        if self.image is None or not self.paths:
            return
        box = self.bounds()
        if box.contains(QPointF(event.pos())):
            x = int((event.x() - box.x()) * self.image.width() / box.width())
            y = int((event.y() - box.y()) * self.image.height() / box.height())
            if x < self.image.width() and y < self.image.height():
                self.picked.emit(x, y)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0c1420"))
        if self.image is None:
            p.setPen(QColor("#c0d2db"))
            p.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, self.message)
            return
        box = self.bounds()
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(box, self.image)
        p.translate(box.topLeft())
        p.scale(box.width() / self.image.width(), box.height() / self.image.height())
        # Cosmetic pens keep boundaries thin as the window is resized.
        for index in sorted(range(len(self.paths)), key=lambda i: i == self.selected):
            selected = index == self.selected
            active = self.active is not None and self.active[index]
            color = "#ffcc59" if selected else "#ff8292" if active else "#61e2de"
            pen = QPen(QColor(color), 2.6 if selected else 2 if active else 1.1)
            pen.setCosmetic(True)
            p.setPen(pen)
            p.drawPath(self.paths[index])


class SignalPanel(QWidget):
    seek = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.values = None
        self.frame = 0
        self.setMinimumHeight(90)
        self.setMaximumHeight(155)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Click the trace to jump to a frame")

    def mousePressEvent(self, event):
        if self.values is not None:
            fraction = np.clip((event.x() - 56) / (self.width() - 76), 0, 1)
            self.seek.emit(round(fraction * (len(self.values) - 1)))

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#152433"))
        if self.values is None:
            p.setPen(QColor("#c0d2db"))
            p.drawText(self.rect(), Qt.AlignCenter, "Select a mask layer to inspect a neuron")
            return
        low, high = self.values.min(), self.values.max()
        xs = np.linspace(56, self.width() - 20, len(self.values))
        height = self.height() - 40
        ys = 12 + height * (high - self.values) / max(high - low, 1e-9)
        for position in (0, .5, 1):
            y = int(12 + height * position)
            p.setPen(QColor("#304351"))
            p.drawLine(56, y, self.width() - 20, y)
            p.setPen(QColor("#afc0cd"))
            tick = high - position * (high - low)
            p.drawText(6, y + 4, f"{tick:.0f}" if abs(tick) >= 100 else f"{tick:.1f}")
        for i in np.linspace(0, len(xs) - 1, 6).astype(int):
            p.drawText(int(xs[i]) - 10, self.height() - 7, str(i + 1))
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor("#64dcd3"), 1.2))
        p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in zip(xs, ys)]))
        x = xs[self.frame]
        p.setPen(QPen(QColor("#ffcc59"), 1.5))
        p.drawLine(QPointF(x, 4), QPointF(x, height + 16))
        p.setBrush(QColor("#ffcc59"))
        p.drawEllipse(QPointF(x, ys[self.frame]), 3.5, 3.5)
