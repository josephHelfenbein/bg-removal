#include "gui/image_view.hpp"

#include <QPainter>
#include <QPalette>

namespace bgremove::gui {
namespace {

constexpr int kCheckerSquare = 8;  // points
constexpr int kMargin = 12;        // points around the image

QPixmap checker_tile() {
  QPixmap tile(2 * kCheckerSquare, 2 * kCheckerSquare);
  tile.fill(QColor(0xcc, 0xcc, 0xcc));
  QPainter p(&tile);
  const QColor light(0xff, 0xff, 0xff);
  p.fillRect(0, 0, kCheckerSquare, kCheckerSquare, light);
  p.fillRect(kCheckerSquare, kCheckerSquare, kCheckerSquare, kCheckerSquare, light);
  return tile;
}

// The largest rect with the image's aspect ratio that fits in `area`,
// centered, and never larger than one image pixel per point (Preview's
// actual size), so small images aren't blown up.
QRectF fitted(const QSizeF& image, const QRectF& area) {
  QSizeF size = image.scaled(area.size(), Qt::KeepAspectRatio);
  if (size.width() > image.width()) size = image;
  return QRectF(area.center() - QPointF(size.width() / 2, size.height() / 2), size);
}

}  // namespace

ImageView::ImageView(QWidget* parent) : QWidget(parent), checker_(checker_tile()) {
  setMinimumSize(320, 240);
  setAutoFillBackground(true);
}

void ImageView::show_image(const QImage& image) {
  image_ = image;
  message_.clear();
  update();
}

void ImageView::show_message(const QString& text) {
  image_ = QImage();
  message_ = text;
  update();
}

void ImageView::paintEvent(QPaintEvent*) {
  QPainter p(this);
  const QRectF area = QRectF(rect()).adjusted(kMargin, kMargin, -kMargin, -kMargin);
  if (image_.isNull()) {
    p.setPen(palette().color(QPalette::PlaceholderText));
    QFont font = p.font();
    font.setPointSizeF(font.pointSizeF() * 1.3);
    p.setFont(font);
    p.drawText(area, Qt::AlignCenter | Qt::TextWordWrap, message_);
    return;
  }
  const QRectF target = fitted(QSizeF(image_.size()), area);
  p.setBrushOrigin(target.topLeft());
  p.fillRect(target, QBrush(checker_));
  p.setRenderHint(QPainter::SmoothPixmapTransform);
  p.drawImage(target, image_);
}

}  // namespace bgremove::gui
