#include "plugin-settings-page.hpp"
#include "sight-model-health.hpp"
#ifdef SIGHT_HAVE_NEURAL_RENDERING
#include "neural-model-settings.hpp"
#endif
#include "../common/preferences.hpp"
#include "../common/model-diagnostics.hpp"
#include <obs-module.h>
#include <util/bmem.h>
#include <QSettings>
#include <QDir>
#include <QLabel>
#include <QLineEdit>
#include <QFileDialog>
#include <QHBoxLayout>
#include <QGroupBox>
#include <QVBoxLayout>
#include <QFormLayout>
#include <QScrollArea>
#include <QDesktopServices>
#include <QUrl>
#include <QFileInfo>

namespace {
std::unique_ptr<plugin_settings::Section> section;
QString configPath(){
    char*p=obs_module_config_path("preferences.ini");
    if(!p)return {};
    auto path=QString::fromUtf8(p);bfree(p);return path;
}
QString pref(const char*key){
    auto path=configPath();if(path.isEmpty())return {};
    return QSettings(path,QSettings::IniFormat).value(key).toString();
}
void link(QVBoxLayout*layout,QWidget*parent,const QString&title,const QString&url){
    auto*label=new QLabel(parent);label->setTextFormat(Qt::RichText);
    label->setText("<a href=\""+url.toHtmlEscaped()+"\">"+title.toHtmlEscaped()+"</a>");
    label->setTextInteractionFlags(Qt::TextBrowserInteraction);
    QObject::connect(label,&QLabel::linkActivated,label,[url](const QString&){QDesktopServices::openUrl(QUrl(url));});
    layout->addWidget(label);
}
const QString docs="https://github.com/myrqyry/live-latent-lab.sight/blob/main/docs/";
QWidget* makePage(QWidget*parent){
    auto*page=new QWidget(parent);
    auto*root=new QVBoxLayout(page);root->setContentsMargins(8,6,8,6);
    auto*scroll=new QScrollArea(page);scroll->setWidgetResizable(true);scroll->setFrameShape(QFrame::NoFrame);root->addWidget(scroll);
    auto*body=new QWidget(scroll);auto*layout=new QVBoxLayout(body);scroll->setWidget(body);
    auto*heading=new QLabel("lll.sight · Models and runtimes",body);auto font=heading->font();font.setBold(true);heading->setFont(font);layout->addWidget(heading);
    auto*healthBox=new QGroupBox("Model Health",body);
    layout->addWidget(healthBox);
    sight_model_health::add(new QVBoxLayout(healthBox),healthBox);
    auto*hint=new QLabel("Choose starting folders for model and runtime file pickers. Existing sources keep their own settings. Downloads open in your browser.",body);
    hint->setWordWrap(true);layout->addWidget(hint);
    auto*form=new QFormLayout;layout->addLayout(form);
    auto picker=[&](const char*key,const QString&title){
        auto*row=new QWidget(body);auto*h=new QHBoxLayout(row);h->setContentsMargins(0,0,0,0);
        auto*edit=new QLineEdit(pref(key),row);edit->setObjectName(key);edit->setReadOnly(true);edit->setPlaceholderText(QString::fromStdString(sight_preferences::default_directory(std::string(key)=="runtimes")));
        auto*browse=new QPushButton("Browse…",row);auto*clear=new QPushButton("Clear",row);
        h->addWidget(edit,1);h->addWidget(browse);h->addWidget(clear);form->addRow(title,row);
        QObject::connect(browse,&QPushButton::clicked,row,[page,edit,key]{auto dir=QFileDialog::getExistingDirectory(page,"Choose folder",edit->text().isEmpty()?QString::fromStdString(sight_preferences::directory(std::string(key)=="runtimes")):edit->text());if(!dir.isEmpty())edit->setText(dir);});
        QObject::connect(clear,&QPushButton::clicked,edit,&QLineEdit::clear);
        QObject::connect(edit,&QLineEdit::textChanged,page,[page]{if(section)section->markDirty(page);});
    };
    picker("models","Model library");picker("runtimes","Runtime library");
    auto* runtimeRow=new QWidget(body);auto* runtimeLayout=new QHBoxLayout(runtimeRow);
    runtimeLayout->setContentsMargins(0,0,0,0);
    auto* sharedRuntime=new QLineEdit(pref("RuntimeOverrides/mediapipe"),runtimeRow);
    sharedRuntime->setObjectName("shared-mediapipe-runtime");
    sharedRuntime->setPlaceholderText("Automatic / existing source settings");
    auto* runtimeBrowse=new QPushButton("Browse…",runtimeRow);
    auto* runtimeReset=new QPushButton("Reset",runtimeRow);
    runtimeReset->setObjectName("reset-shared-mediapipe-runtime");
    runtimeLayout->addWidget(sharedRuntime,1);runtimeLayout->addWidget(runtimeBrowse);runtimeLayout->addWidget(runtimeReset);
    form->addRow("MediaPipe 1.2.3 runtime (all trackers)",runtimeRow);
    auto* runtimeHint=new QLabel("One compatible runtime for every Tracking filter. Changes take effect when filters next update or are recreated. Reset restores automatic discovery and existing per-source selections.",body);
    runtimeHint->setWordWrap(true);layout->addWidget(runtimeHint);
    QObject::connect(sharedRuntime,&QLineEdit::textChanged,page,[page]{if(section)section->markDirty(page);});
    QObject::connect(runtimeReset,&QPushButton::clicked,sharedRuntime,&QLineEdit::clear);
    QObject::connect(runtimeBrowse,&QPushButton::clicked,page,[page,sharedRuntime]{
        auto start=sharedRuntime->text();if(start.isEmpty())start=QString::fromStdString(sight_preferences::directory(true));
        auto path=QFileDialog::getOpenFileName(page,"Choose MediaPipe 1.2.3 runtime",start,"Shared library (*.so)");
        if(!path.isEmpty())sharedRuntime->setText(path);
    });

    auto*note=new QLabel("Changes apply to newly opened file pickers. Use OBS Apply or OK to save.",body);note->setWordWrap(true);note->setObjectName("sight-preferences-status");layout->addWidget(note);
    link(layout,body,"Model compatibility and licensing guide",docs+"model-downloads.md");
    link(layout,body,"Portrait Sketch · AnimeGANv3 ONNX (usage restrictions apply)","https://huggingface.co/vumichien/AnimeGANv3_PortraitSketch");
    link(layout,body,"Subject Cutout · U²-Net","https://github.com/danielgatis/rembg/releases/tag/v0.0.0");
    link(layout,body,"Subject Cutout · U²-NetP","https://huggingface.co/nfa04/u2netp-onnx");
    link(layout,body,"Subject Cutout · MODNet","https://huggingface.co/Xenova/modnet");
    link(layout,body,"Subject Cutout · Longpipe","https://huggingface.co/Longpipe/longpipe");
    link(layout,body,"Depth Camera · Depth Anything V2 Small FP32","https://huggingface.co/onnx-community/depth-anything-v2-small/blob/main/onnx/model.onnx");
    link(layout,body,"Face · MediaPipe Face Landmarker","https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker");
    link(layout,body,"Body · MediaPipe Pose Landmarker","https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker");
    link(layout,body,"Hands · MediaPipe Gesture Recognizer","https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer");
    link(layout,body,"Holistic and object tracking · qualified setup",docs+"model-downloads.md");
    link(layout,body,"MediaPipe 1.2.3 runtime · ABI and checksums",docs+"mediapipe-1.2.3.md");
    link(layout,body,"MediaPipe 1.2.3 · PyPI","https://pypi.org/project/mediapipe/1.2.3/");
#ifdef SIGHT_HAVE_RTMW
    link(layout,body,"WholeBody (RTMW GPU) · setup and qualification","https://github.com/myrqyry/live-latent-lab.sight#optional-gpu-tracking");
#endif
#ifdef SIGHT_HAVE_OCR
    link(layout,body,"OCR · Tesseract language models","https://github.com/tesseract-ocr/tessdata");
#endif
    link(layout,body,"VRM avatar · interoperability guide",docs+"vrm-interoperability.md");
    link(layout,body,"Live2D · optional native development build",docs+"live2d-native.md");
    link(layout,body,"Cubism Native SDK · official download and terms","https://www.live2d.com/en/sdk/download/native/");
    link(layout,body,"Live2D · publication requirements","https://www.live2d.com/en/sdk/license/");
    link(layout,body,"ONNX Runtime · pinned dependency",docs+"onnx-runtime.md");
#ifdef SIGHT_HAVE_NEURAL_RENDERING
    char* modelConfig=obs_module_config_path("neural-rendering.json");
    auto* neural=new sight_nr_settings::Controls(modelConfig?QString::fromUtf8(modelConfig):QString(),body,
        [page]{if(section)section->markDirty(page);});
    bfree(modelConfig);
    layout->addWidget(neural);
    link(layout,body,"Neural Rendering · model and runtime setup",docs+"neural-rendering.md");
#endif
#ifdef SIGHT_HAVE_NATIVE_SD_IMAGE_SOURCE
    link(layout,body,"Stable Diffusion · upstream runtime and model guidance","https://github.com/leejet/stable-diffusion.cpp");
#endif
    layout->addStretch();return page;
}
bool savePage(QWidget*page){
    auto path=configPath();if(path.isEmpty())return false;
    auto runtime=page->findChild<QLineEdit*>("shared-mediapipe-runtime")->text();
    if(!runtime.isEmpty()){
        auto check=sight_diagnostics::check(runtime.toUtf8().toStdString(),sight_diagnostics::Format::MediaPipe123);
        if(!QDir::isAbsolutePath(runtime)||check.type!=OBS_TEXT_INFO_NORMAL){
            page->findChild<QLabel*>("sight-preferences-status")->setText(
                !QDir::isAbsolutePath(runtime)?"Choose an absolute runtime path.":QString::fromStdString(check.text));
            return false;
        }
    }
#ifdef SIGHT_HAVE_NEURAL_RENDERING
    if(auto* neural=dynamic_cast<sight_nr_settings::Controls*>(page->findChild<QGroupBox*>("sight-neural-models"));
       neural&&!neural->save())return false;
#endif
    QSettings settings(path,QSettings::IniFormat);
    settings.setValue("RuntimeOverrides/mediapipe",runtime);
    for(auto key:{"models","runtimes"})settings.setValue(key,page->findChild<QLineEdit*>(key)->text());
    settings.sync();
    bool ok=settings.status()==QSettings::NoError;
    page->findChild<QLabel*>("sight-preferences-status")->setText(ok?"lll.sight preferences saved.":"Could not save lll.sight preferences.");
    return ok;
}
}
namespace sight_preferences {
std::string managed_mediapipe_runtime(){
    auto value=pref("RuntimeOverrides/mediapipe");
    return QDir::isAbsolutePath(value)?value.toUtf8().toStdString():std::string{};
}
std::string configured_directory(bool runtime){
    auto dir=pref(runtime?"runtimes":"models");
    return QFileInfo(dir).isDir()&&!dir.isEmpty()?QDir::cleanPath(dir).toUtf8().toStdString():std::string{};
}
}
void register_sight_settings(){
    if(section||!qobject_cast<QApplication*>(QCoreApplication::instance()))return;
    section=std::make_unique<plugin_settings::Section>("lll.sight","lll.sight",makePage,savePage);
    section->scan();
    blog(LOG_INFO,"[Sight] SIGHT_FULL_SETTINGS_20261125_B71 Native plugin settings bridge registered");
}
void unregister_sight_settings(){section.reset();}
