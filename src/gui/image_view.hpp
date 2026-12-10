#pragma once

#include <QImage>
#include <QPixmap>
#include <QPointF>
#include <QString>
#include <QWidget>

#include "bgremove/edits.hpp"
#include "gui/preview.hpp"

namespace bgremove::gui {

// Shows a cutout over a checkerboard, so transparency shows, or a message in
// the middle when there's no cutout. It starts fitted to the widget and can be
// zoomed and panned the way Preview does it:
//   pinch, or Command-scroll         zoom around the pointer
//   scroll, or drag                  pan, once the image is bigger than the view
//   double-click, or smart zoom      fit, or 100% at the point clicked (200%
//                                    for an image whose fitted size is 100%)
//   zoom_in/out, actual_size, fit    the View menu's commands
// The scale is points per image pixel, so 1 is 100%: one image pixel per
// point, as Preview's actual size. Zooming out past the fitted size goes back
// to fit, which also follows the widget's size.
//
// With the Erase or Restore tool, dragging paints a stroke instead, which the
// view draws tinted at once and reports through stroke_changed(); the window
// has it rendered and puts the result in with update_rows(). Holding Space
// pans as the Pan tool does. While restoring, the original shows faintly
// behind the cutout, so you can see what there is to bring back.
class ImageView : public QWidget {
  Q_OBJECT

 public:
  enum class Tool { Pan, Erase, Restore };

  static constexpr double kMaxScale = 32;
  static constexpr double kMinBrush = 2, kMaxBrush = 500;  // diameters, in points
  static constexpr double kBrushHardness = 0.5;

  explicit ImageView(QWidget* parent = nullptr);

  // Clears the message and any stroke, and fits. `original` is what shows
  // behind the cutout while restoring.
  void show_image(const Preview& preview, const Preview& original = {});
  void show_message(const QString& text);  // clears the image
  // Puts rendered rows into the cutout.
  void update_rows(const PreviewPatch& patch);
  // Stops drawing the last stroke, once its rendered rows are in.
  void clear_stroke();

  bool has_image() const { return !preview_.full.isNull(); }
  bool fitted() const { return fit_; }
  double scale() const;  // points per image pixel

  Tool tool() const { return tool_; }
  void set_tool(Tool tool);
  double brush_size() const { return brush_size_; }  // the diameter, in points
  void set_brush_size(double points);                // clamped to [kMinBrush, kMaxBrush]
  bool painting() const { return painting_; }        // a stroke is being drawn

  void zoom_in();
  void zoom_out();
  void actual_size();
  void fit();
  // Multiplies the scale by `factor`, keeping the image point under `pos`
  // (widget coordinates) where it is.
  void zoom_at(double factor, const QPointF& pos);
  void pan_by(const QPointF& delta);     // in points; moves the image with the pointer
  void toggle_zoom(const QPointF& pos);  // what double-click does at `pos`

  // Where widget point `pos` is on the image, in image pixels.
  QPointF image_point(const QPointF& pos) const;

 signals:
  void zoom_changed(double scale, bool fitted);
  void tool_changed(bgremove::gui::ImageView::Tool tool);
  void brush_size_changed(double points);
  // The stroke being drawn, in image pixels, each time it grows; `done` when
  // the button comes up.
  void stroke_changed(const bgremove::Stroke& stroke, bool done);

 protected:
  bool event(QEvent* event) override;  // pinch gestures
  void paintEvent(QPaintEvent* event) override;
  void resizeEvent(QResizeEvent* event) override;
  void wheelEvent(QWheelEvent* event) override;
  void mousePressEvent(QMouseEvent* event) override;
  void mouseMoveEvent(QMouseEvent* event) override;
  void mouseReleaseEvent(QMouseEvent* event) override;
  void mouseDoubleClickEvent(QMouseEvent* event) override;
  void keyPressEvent(QKeyEvent* event) override;
  void keyReleaseEvent(QKeyEvent* event) override;
  void leaveEvent(QEvent* event) override;
  void focusOutEvent(QFocusEvent* event) override;

 private:
  double fit_scale() const;
  QPointF view_center() const;
  QRectF image_rect() const;  // where the whole image is, in widget coordinates
  void set_scale(double scale, const QPointF& anchor);
  void keep_in_view();
  void changed();
  void update_cursor();
  bool brushing() const;  // a click would paint, not pan
  void draw(QPainter& p, const Preview& preview, const QRectF& visible) const;
  void draw_stroke(QPainter& p) const;
  void draw_brush(QPainter& p) const;
  QRectF brush_rect(const QPointF& pos) const;
  void press(QMouseEvent* event);

  Preview preview_;
  Preview original_;
  QString message_;
  QPixmap checker_;
  bool fit_ = true;
  double scale_ = 1;  // when not fitted
  QPointF center_;    // the image point at the widget's center, in image pixels
  bool dragging_ = false;
  QPointF last_drag_;

  Tool tool_ = Tool::Pan;
  double brush_size_ = 40;
  bool space_ = false;      // Space held: pan whatever the tool
  bool painting_ = false;
  Stroke stroke_;           // the last stroke, drawn tinted until clear_stroke()
  bool show_stroke_ = false;
  QPointF hover_;           // where the brush outline is
  bool hovering_ = false;
};

}  // namespace bgremove::gui
