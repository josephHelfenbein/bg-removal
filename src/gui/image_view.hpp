#pragma once

#include <QImage>
#include <QPixmap>
#include <QString>
#include <QWidget>

namespace bgremove::gui {

// Shows a cutout fitted to the widget over a checkerboard, so transparency
// shows, or a message in the middle when there's no cutout.
class ImageView : public QWidget {
  Q_OBJECT

 public:
  explicit ImageView(QWidget* parent = nullptr);

  void show_image(const QImage& image);  // clears the message
  void show_message(const QString& text);  // clears the image

 protected:
  void paintEvent(QPaintEvent* event) override;

 private:
  QImage image_;
  QString message_;
  QPixmap checker_;
};

}  // namespace bgremove::gui
