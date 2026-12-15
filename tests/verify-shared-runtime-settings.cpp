#include <obs.h>
#include <obs-module.h>
#include <QApplication>
#include <QDialog>
#include <QListWidget>
#include <QStackedWidget>
#include <QDialogButtonBox>
#include <QPushButton>
#include <QTabWidget>
#include <QLineEdit>
#include <QTemporaryDir>
#include <QSettings>
#include <QFile>
#include <QVBoxLayout>
#include <cstdio>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"failed: %s\n",#x);return 1;}}while(false)
int main(int argc,char**argv){
 QApplication app(argc,argv);CHECK(argc==3);
 QTemporaryDir tmp;CHECK(tmp.isValid());
 CHECK(obs_startup("en-US",tmp.path().toUtf8().constData(),nullptr));
 QDialog dialog;dialog.setObjectName("OBSBasicSettings");
 auto* layout=new QVBoxLayout(&dialog);
 auto* nav=new QListWidget(&dialog);nav->setObjectName("listWidget");
 auto* stack=new QStackedWidget(&dialog);stack->setObjectName("settingsPages");
 auto* buttons=new QDialogButtonBox(QDialogButtonBox::Ok|QDialogButtonBox::Cancel|QDialogButtonBox::Apply,&dialog);
 buttons->setObjectName("buttonBox");layout->addWidget(nav);layout->addWidget(stack);layout->addWidget(buttons);
 for(int i=0;i<9;++i){nav->addItem(QString::number(i));stack->addWidget(new QWidget);}
 auto* apply=buttons->button(QDialogButtonBox::Apply);apply->setEnabled(false);
 QObject::connect(buttons,&QDialogButtonBox::clicked,&dialog,[&](QAbstractButton*b){if(buttons->buttonRole(b)==QDialogButtonBox::ApplyRole)apply->setEnabled(false);});
 obs_module_t*m=nullptr;CHECK(obs_open_module(&m,argv[1],argv[2])==MODULE_SUCCESS&&obs_init_module(m));
 obs_post_load_modules();
 auto* tabs=dialog.findChild<QTabWidget*>("plugin-settings-tabs-v1");CHECK(tabs&&tabs->count()==1);
 auto* page=tabs->widget(0);
 auto* edit=page->findChild<QLineEdit*>("shared-mediapipe-runtime");
 CHECK(edit);
 auto* clear=page->findChild<QPushButton*>("reset-shared-mediapipe-runtime");CHECK(clear);
 constexpr const char* id="lll.sight.unified_tracking_filter";
 auto legacyVisible=[&]{
   auto*p=obs_get_source_properties(id);CHECK(p);
   auto* field=obs_properties_get(p,"face_mediapipe_runtime");
   bool visible=field&&obs_property_visible(field);obs_properties_destroy(p);
   return visible?1:0;
 };
 CHECK(legacyVisible());
 const auto good=tmp.filePath("qualified size fixture.so"),bad=tmp.filePath("invalid.so");
 {QFile f(good);CHECK(f.open(QIODevice::WriteOnly));CHECK(f.write("\x7f" "ELF",4)==4);CHECK(f.resize(127908512));}
 {QFile f(bad);CHECK(f.open(QIODevice::WriteOnly));CHECK(f.write("invalid",7)==7);}
 edit->setText(bad);CHECK(apply->isEnabled());apply->click();CHECK(apply->isEnabled()&&legacyVisible());
 edit->setText(good);apply->click();CHECK(!apply->isEnabled()&&!legacyVisible());
 // Every mode's defaults use the managed runtime. Source-specific model
 // settings remain separate; the fixture is never loaded as a library.
 auto*d=obs_get_source_defaults(id);CHECK(d);
 for(auto key:{"face_mediapipe_runtime","body_mediapipe_runtime","hand_mediapipe_runtime","holistic_mediapipe_runtime","object_mediapipe_runtime"})
   CHECK(QString::fromUtf8(obs_data_get_string(d,key))==good);
 auto*p=obs_get_source_properties(id);CHECK(p);
 auto* mode=obs_properties_get(p,"tracking_mode");
 obs_data_set_string(d,"tracking_mode","holistic");obs_property_modified(mode,d);
 CHECK(!obs_property_visible(obs_properties_get(p,"holistic_mediapipe_runtime")));
 CHECK(!obs_property_visible(obs_properties_get(p,"holistic_mediapipe_runtime_diagnostic")));
 CHECK(obs_property_visible(obs_properties_get(p,"holistic_model_path")));
 obs_properties_destroy(p);obs_data_release(d);
 clear->click();apply->click();CHECK(!apply->isEnabled()&&legacyVisible());
 obs_shutdown();puts("SIGHT_SHARED_RUNTIME_SETTINGS_PASS=1");
}
