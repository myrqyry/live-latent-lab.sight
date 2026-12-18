#include "migan/mask-editor.hpp"
#include <QApplication>
#include <QDialog>
#include <QDialogButtonBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMouseEvent>
#include <QPainter>
#include <QPushButton>
#include <QSizePolicy>
#include <QSpinBox>
#include <QTimer>
#include <QVBoxLayout>
#include <array>

namespace sight::migan {
namespace {
class Canvas final : public QWidget {
public:
    explicit Canvas(QWidget *parent, MaskContext context)
        : QWidget(parent), context_(std::move(context)) {
        setObjectName("sightMiganMaskCanvas");
        setMinimumSize(360,220);
        setSizePolicy(QSizePolicy::Expanding,QSizePolicy::Expanding);
        setCursor(Qt::CrossCursor);
    }
    void set_frame(MaskPreview frame) { frame_=std::move(frame); drag_=false; update(); }
    void set_mask(OcrEditorRect mask) { mask_=ocr_editor_clamp(mask); update(); }
    std::function<void(OcrEditorRect)> changed;
protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.fillRect(rect(),palette().brush(QPalette::Base));
        if(frame_.image.isNull()) {
            painter.setPen(palette().color(QPalette::PlaceholderText));
            painter.drawText(rect(),Qt::AlignCenter,tr("Waiting for a source frame…"));
            return;
        }
        auto f=fit(); const QRectF area(f.x,f.y,f.w,f.h);
        painter.setRenderHint(QPainter::SmoothPixmapTransform);
        painter.drawImage(area,frame_.image);
        painter.setClipRect(area);
        const auto mask=pending().value_or(mask_);
        const auto crop=context_(mask);
        if(crop) {
            const QRectF box(f.x+f.w*crop->x()/frame_.width, f.y+f.h*crop->y()/frame_.height,
                f.w*crop->width()/frame_.width, f.h*crop->height()/frame_.height);
            painter.setPen(QPen(Qt::black,3,Qt::DashLine)); painter.drawRect(box);
            painter.setPen(QPen(Qt::white,1,Qt::DashLine)); painter.drawRect(box);
        }
        const auto box=display(f,mask);
        const QColor ink=crop?palette().color(QPalette::Highlight):QColor(235,99,105);
        auto shade=ink; shade.setAlpha(60);
        painter.fillRect(box,shade);
        painter.setPen(QPen(Qt::black,3)); painter.drawRect(box);
        painter.setPen(QPen(ink,2)); painter.drawRect(box);
    }
    void mousePressEvent(QMouseEvent* event) override {
        const auto f=fit();
        if(event->button()!=Qt::LeftButton || !QRectF(f.x,f.y,f.w,f.h).contains(event->position()))
            return;
        start_=end_=event->position(); drag_=true;
        moving_=display(f,mask_).contains(start_) && !event->modifiers().testFlag(Qt::ShiftModifier);
        event->accept(); update();
    }
    void mouseMoveEvent(QMouseEvent* event) override {
        if(drag_) { end_=event->position(); event->accept(); update(); }
    }
    void mouseReleaseEvent(QMouseEvent* event) override {
        if(!drag_ || event->button()!=Qt::LeftButton)return;
        end_=event->position();
        auto next=pending(); drag_=false;
        if(next&&changed)changed(*next);
        event->accept(); update();
    }
private:
    OcrEditorFit fit() const {return ocr_editor_fit(width(),height(),frame_.width,frame_.height);}
    static QRectF display(OcrEditorFit f,OcrEditorRect r) {
        return {f.x+f.w*r.x/100.,f.y+f.h*r.y/100.,f.w*r.w/100.,f.h*r.h/100.};
    }
    std::optional<OcrEditorRect> pending() const {
        if(!drag_)return {};
        const auto f=fit();
        if(!moving_)return ocr_editor_drag(f,start_.x(),start_.y(),end_.x(),end_.y());
        if(f.w<=0||f.h<=0)return {};
        const int dx=int(std::round(100*(end_.x()-start_.x())/f.w));
        const int dy=int(std::round(100*(end_.y()-start_.y())/f.h));
        auto moved=mask_;
        moved.x=std::clamp(moved.x+dx,0,100-moved.w);
        moved.y=std::clamp(moved.y+dy,0,100-moved.h);
        return moved;
    }
    MaskPreview frame_;
    OcrEditorRect mask_;
    MaskContext context_;
    QPointF start_,end_;
    bool drag_=false,moving_=false;
};
}
std::optional<OcrEditorRect> edit_mask(OcrEditorRect initial,unsigned width,
    unsigned height,MaskRequest request,MaskRead read,MaskContext context) {
    QDialog dialog;
    dialog.setObjectName("sightMiganMaskEditor");
    dialog.setWindowTitle(QObject::tr("lll.sight · MI-GAN mask"));
    dialog.setWindowModality(Qt::ApplicationModal);
    dialog.resize(780,550);
    auto* layout=new QVBoxLayout(&dialog);
    auto* help=new QLabel(QObject::tr("Drag to draw a mask. Drag inside it to move it, or Shift-drag to redraw it. The dashed outline is the context sampled by MI-GAN."),&dialog);
    help->setWordWrap(true); layout->addWidget(help);
    auto* canvas=new Canvas(&dialog,context); layout->addWidget(canvas,1);
    auto* row=new QHBoxLayout; layout->addLayout(row);
    std::array<QSpinBox*,4> spins{};
    const std::array<const char*,4> labels{"Left","Top","Width","Height"};
    for(int i=0;i<4;++i) {
        auto* label=new QLabel(QObject::tr(labels[i]),&dialog);
        auto* spin=new QSpinBox(&dialog); spins[i]=spin; label->setBuddy(spin);
        spin->setObjectName(QString("sightMiganCoord%1").arg(i));
        spin->setRange(i<2?0:1,i<2?99:100); spin->setSuffix("%");
        row->addWidget(label); row->addWidget(spin);
    }
    auto* refresh=new QPushButton(QObject::tr("Refresh snapshot"),&dialog); row->addWidget(refresh);
    auto* status=new QLabel(&dialog); status->setWordWrap(true); layout->addWidget(status);
    auto* buttons=new QDialogButtonBox(QDialogButtonBox::Ok|QDialogButtonBox::Cancel,&dialog);
    layout->addWidget(buttons);
    auto* ok=buttons->button(QDialogButtonBox::Ok);
    bool syncing=false,has_frame=false;
    auto mask=ocr_editor_clamp(initial);
    QString frame_status;
    auto sync=[&] {
        syncing=true;
        const std::array values{mask.x,mask.y,mask.w,mask.h};
        for(size_t i=0;i<spins.size();++i)spins[i]->setValue(values[i]);
        syncing=false;
        canvas->set_mask(mask);
        const bool valid=bool(context(mask));
        status->setText(has_frame&&!valid
            ? QObject::tr("This mask is too large for a square context or too small. Adjust the rectangle.")
            : frame_status);
        ok->setEnabled(has_frame&&valid);
    };
    auto edit=[&](OcrEditorRect value) {mask=ocr_editor_clamp(value);sync();};
    canvas->changed=edit;
    for(auto* spin:spins) QObject::connect(spin,qOverload<int>(&QSpinBox::valueChanged),&dialog,[&] {
        if(!syncing)edit({spins[0]->value(),spins[1]->value(),spins[2]->value(),spins[3]->value()});
    });
    QObject::connect(buttons,&QDialogButtonBox::accepted,&dialog,&QDialog::accept);
    QObject::connect(buttons,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);
    QTimer timer; timer.setInterval(60);
    int attempts=0;
    auto begin=[&] {
        has_frame=false; attempts=0; canvas->set_frame({});
        frame_status=QObject::tr("Waiting for a source frame…"); sync(); request(); timer.start();
    };
    QObject::connect(refresh,&QPushButton::clicked,&dialog,begin);
    QObject::connect(&timer,&QTimer::timeout,&dialog,[&] {
        if(auto frame=read(); frame&&!frame->image.isNull()) {
            timer.stop();
            if(frame->width!=width||frame->height!=height)
                frame_status=QObject::tr("Source dimensions changed. Cancel and reopen the editor.");
            else {
                canvas->set_frame(std::move(*frame)); has_frame=true;
                frame_status=QObject::tr("Frozen source snapshot. Apply with OK, or Cancel to discard.");
            }
            sync();
        } else if(++attempts>=100) {
            timer.stop();
            frame_status=QObject::tr("No frame received. Make this source visible and refresh."); sync();
        }
    });
    begin();
    if(dialog.exec()!=QDialog::Accepted||!has_frame||!context(mask))return {};
    return mask;
}
}

namespace sight::migan {
namespace {
class PaintCanvas final : public QWidget {
public:
    PaintCanvas(QWidget* parent,PaintedMask initial,PaintedContext context)
        : QWidget(parent),mask(std::move(initial)),context_(std::move(context)) {
        setObjectName("sightMiganPaintCanvas");
        setMinimumSize(360,220);
        setSizePolicy(QSizePolicy::Expanding,QSizePolicy::Expanding);
        setCursor(Qt::CrossCursor);
        redraw_overlay();
    }
    PaintedMask mask;
    int radius=6;
    bool erase=false;
    std::function<void()> changed;
    void set_frame(MaskPreview frame){frame_=std::move(frame);stroke_=false;update();}
    void clear_mask(){mask.pixels.fill(0);redraw_overlay();}
protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.fillRect(rect(),palette().brush(QPalette::Base));
        if(frame_.image.isNull()){
            painter.setPen(palette().color(QPalette::PlaceholderText));
            painter.drawText(rect(),Qt::AlignCenter,tr("Waiting for a source frame…"));
            return;
        }
        const auto f=fit();
        const QRectF area(f.x,f.y,f.w,f.h);
        painter.setRenderHint(QPainter::SmoothPixmapTransform);
        painter.drawImage(area,frame_.image);
        painter.setRenderHint(QPainter::SmoothPixmapTransform,false);
        painter.drawImage(area,overlay_);
        if(auto bounds=mask.bounds())
            if(auto crop=context_(*bounds)){
                const QRectF box(f.x+f.w*crop->x()/frame_.width,f.y+f.h*crop->y()/frame_.height,
                    f.w*crop->width()/frame_.width,f.h*crop->height()/frame_.height);
                painter.setPen(QPen(Qt::black,3,Qt::DashLine));painter.drawRect(box);
                painter.setPen(QPen(Qt::white,1,Qt::DashLine));painter.drawRect(box);
            }
    }
    void mousePressEvent(QMouseEvent* event) override {
        if(event->button()!=Qt::LeftButton&&event->button()!=Qt::RightButton)return;
        const auto f=fit();
        if(!QRectF(f.x,f.y,f.w,f.h).contains(event->position()))return;
        last_=point(event->position());
        button_=event->button();
        stroke_=true;ink_=!erase&&button_==Qt::LeftButton;
        draw_to(last_);
        event->accept();
    }
    void mouseMoveEvent(QMouseEvent* event) override {
        if(stroke_&&event->buttons().testFlag(button_)){draw_to(point(event->position()));event->accept();}
    }
    void mouseReleaseEvent(QMouseEvent* event) override {
        if(stroke_&&event->button()==button_){draw_to(point(event->position()));stroke_=false;event->accept();}
    }
private:
    MaskPreview frame_;
    PaintedContext context_;
    QImage overlay_;
    QPoint last_;
    bool stroke_=false,ink_=true;
    Qt::MouseButton button_=Qt::NoButton;

    OcrEditorFit fit() const {return ocr_editor_fit(width(),height(),frame_.width,frame_.height);}
    QPoint point(QPointF p) const {
        const auto f=fit();
        auto coord=[](double x,double length){return int(std::clamp(x/length,0.,1.)*(mask_side-1));};
        return {coord(p.x()-f.x,f.w),coord(p.y()-f.y,f.h)};
    }
    void draw_to(QPoint next){
        const int dx=next.x()-last_.x(),dy=next.y()-last_.y();
        const int steps=std::max(1,std::max(std::abs(dx),std::abs(dy)));
        for(int i=0;i<=steps;++i)
            mask.dab(last_.x()+dx*i/steps,last_.y()+dy*i/steps,radius,ink_);
        last_=next;
        redraw_overlay();
    }
    void redraw_overlay(){
        overlay_=QImage(mask_side,mask_side,QImage::Format_ARGB32_Premultiplied);
        const auto ink=palette().color(QPalette::Highlight);
        const auto shade=qPremultiply(qRgba(ink.red(),ink.green(),ink.blue(),120));
        for(int y=0;y<mask_side;++y){
            auto* line=reinterpret_cast<QRgb*>(overlay_.scanLine(y));
            for(int x=0;x<mask_side;++x)line[x]=mask.pixels[size_t(y)*mask_side+x]?shade:0;
        }
        update();
        if(changed)changed();
    }
};
}

std::optional<PaintedMask> paint_mask(PaintedMask initial,unsigned width,unsigned height,
    MaskRequest request,MaskRead read,PaintedContext context){
    QDialog dialog;
    dialog.setObjectName("sightMiganPaintEditor");
    dialog.setWindowTitle(QObject::tr("lll.sight · Paint MI-GAN mask"));
    dialog.setWindowModality(Qt::ApplicationModal);
    dialog.resize(780,550);
    auto* layout=new QVBoxLayout(&dialog);
    auto* help=new QLabel(QObject::tr("Paint the area to replace. Right-drag or select Eraser to make holes. The dashed outline shows the square context. The mask stays fixed to this source size and does not track motion."),&dialog);
    help->setWordWrap(true);layout->addWidget(help);
    if(!initial.matches(width,height)){
        initial={};
        initial.source_width=width;initial.source_height=height;
    }
    auto* canvas=new PaintCanvas(&dialog,std::move(initial),context);layout->addWidget(canvas,1);
    auto* tools=new QHBoxLayout;layout->addLayout(tools);
    auto* size=new QSpinBox(&dialog);size->setRange(1,24);size->setValue(canvas->radius);
    auto* label=new QLabel(QObject::tr("Brush size"),&dialog);label->setBuddy(size);
    auto* erase=new QPushButton(QObject::tr("Eraser"),&dialog);erase->setCheckable(true);
    auto* clear=new QPushButton(QObject::tr("Clear mask"),&dialog);
    auto* refresh=new QPushButton(QObject::tr("Refresh snapshot"),&dialog);
    tools->addWidget(label);tools->addWidget(size);tools->addWidget(erase);tools->addWidget(clear);
    tools->addStretch(1);tools->addWidget(refresh);
    QObject::connect(size,qOverload<int>(&QSpinBox::valueChanged),&dialog,[&](int value){canvas->radius=value;});
    QObject::connect(erase,&QPushButton::toggled,&dialog,[&](bool on){canvas->erase=on;});
    QObject::connect(clear,&QPushButton::clicked,&dialog,[&]{canvas->clear_mask();});
    auto* status=new QLabel(&dialog);status->setWordWrap(true);layout->addWidget(status);
    auto* buttons=new QDialogButtonBox(QDialogButtonBox::Ok|QDialogButtonBox::Cancel,&dialog);
    layout->addWidget(buttons);
    auto* ok=buttons->button(QDialogButtonBox::Ok);
    QTimer timer;timer.setInterval(60);
    bool has_frame=false;
    int attempts=0;
    QString frame_status;
    auto valid=[&](){
        auto bounds=canvas->mask.bounds();
        return !bounds||bool(context(*bounds));
    };
    auto sync=[&](){
        ok->setEnabled(has_frame&&valid());
        status->setText(has_frame&&!valid()
            ? QObject::tr("The painted area cannot fit in one square context. Erase or redraw a smaller area.")
            : frame_status);
    };
    canvas->changed=sync;
    auto begin=[&](){
        has_frame=false;attempts=0;canvas->set_frame({});
        frame_status=QObject::tr("Waiting for a source frame…");sync();request();timer.start();
    };
    QObject::connect(refresh,&QPushButton::clicked,&dialog,begin);
    QObject::connect(&timer,&QTimer::timeout,&dialog,[&]{
        if(auto frame=read();frame&&!frame->image.isNull()){
            timer.stop();
            if(frame->width!=width||frame->height!=height)
                frame_status=QObject::tr("Source dimensions changed. Cancel and reopen the editor.");
            else {
                has_frame=true;canvas->set_frame(std::move(*frame));
                frame_status=QObject::tr("Frozen source snapshot. Apply with OK, or Cancel to discard.");
            }
            sync();
        }else if(++attempts>=100){
            timer.stop();frame_status=QObject::tr("No frame received. Make this source visible and refresh.");sync();
        }
    });
    QObject::connect(buttons,&QDialogButtonBox::accepted,&dialog,&QDialog::accept);
    QObject::connect(buttons,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);
    begin();
    if(dialog.exec()!=QDialog::Accepted||!has_frame||!valid())return {};
    return canvas->mask;
}
}
