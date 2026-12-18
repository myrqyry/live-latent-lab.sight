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
#include <QTreeWidget>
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
 auto* health=page->findChild<QTreeWidget*>("sight-model-health");
 auto* refresh=page->findChild<QPushButton*>("sight-model-health-refresh");
 CHECK(health&&refresh&&!apply->isEnabled());
 obs_source_info health_fixture{};
 health_fixture.id="lll.sight.health_fixture";
 health_fixture.type=OBS_SOURCE_TYPE_INPUT;
 health_fixture.output_flags=OBS_SOURCE_CUSTOM_DRAW;
 health_fixture.get_name=[](void*) -> const char* {return "Health fixture";};
 health_fixture.create=[](obs_data_t*,obs_source_t*) -> void* {static int opaque;return &opaque;};
 health_fixture.destroy=[](void*){};
 obs_register_source(&health_fixture);
 auto* fixture=obs_source_create("lll.sight.health_fixture","Health fixture",nullptr,nullptr);
 CHECK(fixture);
 bool recovered=false;
 proc_handler_add(obs_source_get_proc_handler(fixture),
    "void sight_model_health_v1(out string phase, out string backend, out string health, out string error, out string model, out int age_ms, out float rate)",
    [](void* p,calldata_t* out){
      const bool ready=*static_cast<bool*>(p);
      calldata_set_string(out,"phase",ready?"loaded":"failed");
      calldata_set_string(out,"backend",ready?"CUDA":"");
      calldata_set_string(out,"health",ready?"recent":"unavailable");
      calldata_set_string(out,"error",ready?"":"Wrong tensor shape");
      calldata_set_string(out,"model","local-fixture.onnx");
      calldata_set_int(out,"age_ms",ready?50:-1);
      calldata_set_float(out,"rate",ready?12.:0);
    },&recovered);
 auto findHealth=[&](const QString&state){
   for(int n=0;n<health->topLevelItemCount();++n){
     auto*row=health->topLevelItem(n);
     if(row->text(0).contains("Health fixture")&&row->text(1).contains(state))return row;
   }
   return static_cast<QTreeWidgetItem*>(nullptr);
 };
 refresh->click();
 CHECK(findHealth("Failed")&&!apply->isEnabled());
 CHECK(findHealth("Failed")->text(3).contains("Wrong tensor shape"));
 recovered=true;refresh->click();
 CHECK(findHealth("Recent result")&&findHealth("Recent result")->text(2).contains("CUDA"));
 CHECK(findHealth("Recent result")->text(3).contains("local-fixture.onnx"));
 obs_source_set_enabled(fixture,false);refresh->click();
 CHECK(findHealth("Disabled")&&!apply->isEnabled());
 obs_source_release(fixture);obs_wait_for_destroy_queue();refresh->click();
 CHECK(!findHealth("Disabled")&&!apply->isEnabled());

 auto* edit=page->findChild<QLineEdit*>("shared-mediapipe-runtime");
 CHECK(edit);
 auto* clear=page->findChild<QPushButton*>("reset-shared-mediapipe-runtime");CHECK(clear);
 auto*depth=obs_get_source_properties("lll.sight.depth_filter");CHECK(depth);
 auto*formats=obs_properties_get(depth,"sight_depth_model_formats");CHECK(formats);
 const auto formatText=QString::fromUtf8(obs_property_description(formats));
 CHECK(formatText.contains("Depth Anything V2 Small FP32 ONNX")&&formatText.contains("relative depth"));
 obs_properties_destroy(depth);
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
 obs_data_set_string(d,"tracking_mode","object");obs_property_modified(mode,d);
 auto* categories=obs_properties_get(p,"object_category_mode");
 CHECK(categories&&obs_property_list_item_count(categories)==3);
 CHECK(obs_properties_get(p,"object_category_labels"));
 CHECK(obs_data_get_int(d,"object_category_mode")==0);
 obs_data_set_string(d,"tracking_mode","hand");obs_property_modified(mode,d);
 CHECK(obs_properties_get(p,"hand_gesture_min_score")&&obs_properties_get(p,"hand_gesture_labels"));
 CHECK(obs_data_get_int(d,"hand_gesture_min_score")==0);
 obs_data_set_string(d,"tracking_mode","rtmw");obs_property_modified(mode,d);
 if(auto* policy=obs_properties_get(p,"rtmw_rtmw_subject_selection")){
   CHECK(obs_property_list_item_count(policy)==3);
   CHECK(obs_data_get_int(d,"rtmw_rtmw_subject_selection")==0);
 }
 obs_properties_destroy(p);obs_data_release(d);
 clear->click();apply->click();CHECK(!apply->isEnabled()&&legacyVisible());
 // Latent sources are excluded in lean builds; test their controls when present.
 if(auto* latent=obs_get_source_properties("lll.sight.sd_latent_processor_source")){
   auto* effect=obs_properties_get(latent,"latent_mode");
   auto* channels=obs_properties_get(latent,"latent_channels");
   auto* dx=obs_properties_get(latent,"latent_dx");
   auto* step=obs_properties_get(latent,"latent_step");
   auto* second=obs_properties_get(latent,"mix_stream");
   CHECK(effect&&channels&&dx&&step&&second);
   CHECK(obs_property_list_item_count(channels)==16&&!obs_property_visible(channels));
   bool has_six=false;
   for(size_t n=0;n<16;++n)if(obs_property_list_item_int(channels,n)==6)
       has_six=std::string(obs_property_list_item_name(channels,n))=="2 + 3";
   CHECK(has_six);
   auto* cfg=obs_data_create();obs_data_set_int(cfg,"latent_channels",6);
   obs_data_set_int(cfg,"latent_mode",2);CHECK(obs_property_modified(effect,cfg));
   CHECK(obs_property_visible(dx)&&obs_property_visible(channels)&&!obs_property_visible(step)&&!obs_property_visible(second));
   obs_data_set_int(cfg,"latent_mode",4);CHECK(obs_property_modified(effect,cfg));
   CHECK(!obs_property_visible(dx)&&obs_property_visible(second)&&obs_data_get_int(cfg,"latent_channels")==6);
   obs_data_release(cfg);obs_properties_destroy(latent);
 }

 obs_shutdown();puts("SIGHT_SHARED_RUNTIME_SETTINGS_PASS=1");
}
