#include "gui/image_view.hpp"

#include <QKeyEvent>
#include <QMouseEvent>
#include <QNativeGestureEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPalette>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>

namespace bgremove::gui {
namespace {

constexpr int kCheckerSquare = 8;     // points
constexpr int kMargin = 12;           // points around the fitted image
constexpr double kZoomStep = 1.25;    // per Zoom In or Zoom Out
constexpr double kWheelZoom = 1.002;  // per unit of Command-scroll (120 units per mouse wheel notch)
constexpr double kSharpFrom = 2;      // device pixels per image pixel where pixels stop being smoothed
constexpr double kOriginalOpacity = 0.3;  // of the original behind the cutout while restoring
// The tints a stroke is drawn in until it's rendered.
const QColor kEraseTint(255, 59, 48, 110);
const QColor kRestoreTint(52, 199, 89, 110);

QPixmap checker_tile() {
  QPixmap tile(2 * kCheckerSquare, 2 * kCheckerSquare);
  tile.fill(QColor(0xcc, 0xcc, 0xcc));
  QPainter p(&tile);
  const QColor light(0xff, 0xff, 0xff);
  p.fillRect(0, 0, kCheckerSquare, kCheckerSquare, light);
  p.fillRect(kCheckerSquare, kCheckerSquare, kCheckerSquare, kCheckerSquare, light);
  return tile;
}

}  // namespace

ImageView::ImageView(QWidget* parent) : QWidget(parent), checker_(checker_tile()) {
  setMinimumSize(320, 240);
  setAutoFillBackground(true);
  setMouseTracking(true);  // for the brush outline
  setFocusPolicy(Qt::StrongFocus);  // for Space
}

void ImageView::show_image(const Preview& preview, const Preview& original) {
  preview_ = preview;
  original_ = original;
  message_.clear();
  painting_ = show_stroke_ = false;
  fit();
}

void ImageView::show_message(const QString& text) {
  preview_ = original_ = Preview();
  message_ = text;
  fit_ = true;
  dragging_ = painting_ = show_stroke_ = false;
  changed();
}

void ImageView::update_rows(const PreviewPatch& patch) {
  apply_patch(preview_, patch);
  update();
}

void ImageView::clear_stroke() {
  show_stroke_ = false;
  update();
}

void ImageView::set_tool(Tool tool) {
  if (tool == tool_) return;
  tool_ = tool;
  update_cursor();
  update();
  emit tool_changed(tool);
}

void ImageView::set_brush_size(double points) {
  points = std::clamp(points, kMinBrush, kMaxBrush);
  if (points == brush_size_) return;
  brush_size_ = points;
  update();
  emit brush_size_changed(points);
}

bool ImageView::brushing() const { return has_image() && tool_ != Tool::Pan && !space_; }

// The largest scale that shows the whole image within the margins, and never
// more than 100%, so small images aren't blown up.
double ImageView::fit_scale() const {
  if (!has_image()) return 1;
  const QSizeF area = QSizeF(size()) - QSizeF(2 * kMargin, 2 * kMargin);
  const QSizeF image = preview_.full.size();
  return std::clamp(std::min(area.width() / image.width(), area.height() / image.height()), 1e-6, 1.0);
}

double ImageView::scale() const { return fit_ ? fit_scale() : scale_; }

QPointF ImageView::view_center() const { return QRectF(rect()).center(); }

QPointF ImageView::image_point(const QPointF& pos) const { return center_ + (pos - view_center()) / scale(); }

QRectF ImageView::image_rect() const {
  const double s = scale();
  return QRectF(view_center() - center_ * s, QSizeF(preview_.full.size()) * s);
}

void ImageView::zoom_in() { zoom_at(kZoomStep, view_center()); }
void ImageView::zoom_out() { zoom_at(1 / kZoomStep, view_center()); }

void ImageView::actual_size() {
  if (has_image()) set_scale(1, view_center());
}

void ImageView::fit() {
  fit_ = true;
  if (has_image()) center_ = QRectF(preview_.full.rect()).center();
  changed();
}

void ImageView::zoom_at(double factor, const QPointF& pos) {
  if (has_image()) set_scale(scale() * factor, pos);
}

// Zooms to `scale`, keeping the image point under `anchor` under it. At or
// below the fitted size it fits.
void ImageView::set_scale(double scale, const QPointF& anchor) {
  if (scale <= fit_scale()) {
    fit();
    return;
  }
  const QPointF point = image_point(anchor);
  fit_ = false;
  scale_ = std::min(scale, kMaxScale);
  center_ = point - (anchor - view_center()) / scale_;
  keep_in_view();
  changed();
}

void ImageView::toggle_zoom(const QPointF& pos) {
  if (!has_image()) return;
  if (!fit_) {
    fit();
    return;
  }
  // A small image is already at 100% when it fits.
  set_scale(fit_scale() < 1 ? 1 : 2, pos);
}

void ImageView::pan_by(const QPointF& delta) {
  if (!has_image() || fit_) return;
  center_ -= delta / scale_;
  keep_in_view();
  update();
}

// Along each axis, an image narrower than the view stays centered on it, and
// a wider one can't be panned past its edges.
void ImageView::keep_in_view() {
  const double s = scale();
  const QSizeF image = preview_.full.size(), half = QSizeF(size()) / (2 * s);
  center_.setX(image.width() <= 2 * half.width() ? image.width() / 2
                                                 : std::clamp(center_.x(), half.width(), image.width() - half.width()));
  center_.setY(image.height() <= 2 * half.height()
                   ? image.height() / 2
                   : std::clamp(center_.y(), half.height(), image.height() - half.height()));
}

void ImageView::changed() {
  update_cursor();
  update();
  emit zoom_changed(scale(), fit_);
}

// A cross where clicking paints (the brush's outline goes around it), an
// open hand where dragging pans.
void ImageView::update_cursor() {
  const bool pannable = has_image() && !fit_;
  setCursor(dragging_    ? Qt::ClosedHandCursor
            : brushing() ? Qt::CrossCursor
            : pannable   ? Qt::OpenHandCursor
                         : Qt::ArrowCursor);
}

void ImageView::paintEvent(QPaintEvent*) {
  QPainter p(this);
  if (!has_image()) {
    p.setPen(palette().color(QPalette::PlaceholderText));
    QFont font = p.font();
    font.setPointSizeF(font.pointSizeF() * 1.3);
    p.setFont(font);
    p.drawText(QRectF(rect()).adjusted(kMargin, kMargin, -kMargin, -kMargin), Qt::AlignCenter | Qt::TextWordWrap,
               message_);
    return;
  }
  const QRectF image = image_rect();
  const QRectF visible = image.intersected(QRectF(rect()));
  if (!visible.isEmpty()) {
    p.setBrushOrigin(image.topLeft());
    p.fillRect(visible, QBrush(checker_));
    if (tool_ == Tool::Restore && !original_.full.isNull()) {
      p.setOpacity(kOriginalOpacity);
      draw(p, original_, visible);
      p.setOpacity(1);
    }
    draw(p, preview_, visible);
  }
  if (show_stroke_) draw_stroke(p);
  if (hovering_ && brushing()) draw_brush(p);
}

// Only the visible part is drawn, from the small preview when it has enough
// pixels for this scale and from the full one when it doesn't.
void ImageView::draw(QPainter& p, const Preview& preview, const QRectF& visible) const {
  const double s = scale();
  const QRectF image = image_rect();
  const double device_scale = s * devicePixelRatioF();
  const double small_ratio = double(preview.small.width()) / preview.full.width();
  const QImage& source = device_scale <= small_ratio ? preview.small : preview.full;
  const double ratio = double(source.width()) / preview.full.width();
  const QRectF source_rect((visible.topLeft() - image.topLeft()) / s * ratio, visible.size() / s * ratio);
  p.setRenderHint(QPainter::SmoothPixmapTransform, device_scale < kSharpFrom);
  p.drawImage(visible, source, source_rect);
}

// The stroke as a tinted band its width, until the rendered rows replace it.
void ImageView::draw_stroke(QPainter& p) const {
  if (stroke_.points.empty()) return;
  const double s = scale();
  const QPointF origin = image_rect().topLeft();
  const auto at = [&](const Point& pt) { return origin + QPointF(pt.x, pt.y) * s; };
  const QColor tint = stroke_.brush == Brush::Restore ? kRestoreTint : kEraseTint;
  p.setRenderHint(QPainter::Antialiasing);
  if (stroke_.points.size() == 1) {
    const double r = stroke_.radius * s;
    p.setPen(Qt::NoPen);
    p.setBrush(tint);
    p.drawEllipse(at(stroke_.points.front()), r, r);
    return;
  }
  QPainterPath path(at(stroke_.points.front()));
  for (size_t i = 1; i < stroke_.points.size(); ++i) path.lineTo(at(stroke_.points[i]));
  p.setPen(QPen(tint, 2 * stroke_.radius * s, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
  p.setBrush(Qt::NoBrush);
  p.drawPath(path);
}

// The brush's outline, dark with a light edge inside so it shows on anything.
void ImageView::draw_brush(QPainter& p) const {
  const double r = brush_size_ / 2;
  p.setRenderHint(QPainter::Antialiasing);
  p.setBrush(Qt::NoBrush);
  p.setPen(QPen(QColor(0, 0, 0, 170), 1));
  p.drawEllipse(hover_, r, r);
  if (r > 2) {
    p.setPen(QPen(QColor(255, 255, 255, 170), 1));
    p.drawEllipse(hover_, r - 1, r - 1);
  }
}

QRectF ImageView::brush_rect(const QPointF& pos) const {
  const double r = brush_size_ / 2 + 2;
  return QRectF(pos - QPointF(r, r), QSizeF(2 * r, 2 * r));
}

void ImageView::resizeEvent(QResizeEvent* event) {
  QWidget::resizeEvent(event);
  if (!has_image()) return;
  if (fit_) {
    changed();  // the fitted scale follows the size
  } else if (scale_ <= fit_scale()) {
    fit();
  } else {
    keep_in_view();
  }
}

// Command-scroll zooms around the pointer; plain scrolling pans. (Qt calls
// the Command key Control on macOS.)
void ImageView::wheelEvent(QWheelEvent* event) {
  if (!has_image()) return;
  if (event->modifiers() & Qt::ControlModifier) {
    zoom_at(std::pow(kWheelZoom, event->angleDelta().y()), event->position());
  } else {
    // A trackpad gives pixels; a mouse wheel only angles, 120 per notch.
    const QPointF delta = event->pixelDelta().isNull() ? QPointF(event->angleDelta()) / 120 * 40
                                                       : QPointF(event->pixelDelta());
    pan_by(delta);
  }
  event->accept();
}

// The trackpad's pinch, and its two-finger double tap (smart zoom).
bool ImageView::event(QEvent* event) {
  if (event->type() == QEvent::NativeGesture && has_image()) {
    const auto* gesture = static_cast<QNativeGestureEvent*>(event);
    if (gesture->gestureType() == Qt::ZoomNativeGesture) {
      zoom_at(1 + gesture->value(), gesture->position());
      return true;
    }
    if (gesture->gestureType() == Qt::SmartZoomNativeGesture) {
      toggle_zoom(gesture->position());
      return true;
    }
  }
  return QWidget::event(event);
}

// Starts a stroke with a brush, or a drag to pan.
void ImageView::press(QMouseEvent* event) {
  if (event->button() != Qt::LeftButton || !has_image()) return;
  if (brushing()) {
    painting_ = show_stroke_ = true;
    stroke_ = Stroke();
    stroke_.brush = tool_ == Tool::Restore ? Brush::Restore : Brush::Erase;
    stroke_.radius = brush_size_ / 2 / scale();
    stroke_.hardness = kBrushHardness;
    const QPointF at = image_point(event->position());
    stroke_.points.push_back({at.x(), at.y()});
    emit stroke_changed(stroke_, false);
    update();
  } else if (!fit_) {
    dragging_ = true;
    last_drag_ = event->position();
    update_cursor();
  }
}

void ImageView::mousePressEvent(QMouseEvent* event) { press(event); }

void ImageView::mouseMoveEvent(QMouseEvent* event) {
  const QPointF old = hover_;
  hover_ = event->position();
  hovering_ = true;
  if (painting_) {
    const QPointF at = image_point(hover_);
    const Point& last = stroke_.points.back();
    if (at.x() != last.x || at.y() != last.y) {
      stroke_.points.push_back({at.x(), at.y()});
      emit stroke_changed(stroke_, false);
    }
    update();
  } else if (dragging_) {
    pan_by(hover_ - last_drag_);
    last_drag_ = hover_;
  } else if (brushing()) {
    update(brush_rect(old).united(brush_rect(hover_)).toAlignedRect());
  }
}

void ImageView::mouseReleaseEvent(QMouseEvent* event) {
  if (event->button() != Qt::LeftButton) return;
  if (painting_) {
    painting_ = false;
    emit stroke_changed(stroke_, true);
  }
  if (dragging_) {
    dragging_ = false;
    update_cursor();
  }
}

// With a brush a double-click is two dabs, not a zoom.
void ImageView::mouseDoubleClickEvent(QMouseEvent* event) {
  if (brushing()) press(event);
  else if (event->button() == Qt::LeftButton) toggle_zoom(event->position());
}

// Space held pans whatever the tool.
void ImageView::keyPressEvent(QKeyEvent* event) {
  if (event->key() != Qt::Key_Space) {
    QWidget::keyPressEvent(event);
  } else if (!event->isAutoRepeat()) {
    space_ = true;
    update_cursor();
    update();
  }
}

void ImageView::keyReleaseEvent(QKeyEvent* event) {
  if (event->key() != Qt::Key_Space) {
    QWidget::keyReleaseEvent(event);
  } else if (!event->isAutoRepeat()) {
    space_ = false;
    update_cursor();
    update();
  }
}

void ImageView::leaveEvent(QEvent* event) {
  hovering_ = false;
  update();
  QWidget::leaveEvent(event);
}

void ImageView::focusOutEvent(QFocusEvent* event) {
  space_ = false;  // its release goes elsewhere
  update_cursor();
  QWidget::focusOutEvent(event);
}

}  // namespace bgremove::gui
