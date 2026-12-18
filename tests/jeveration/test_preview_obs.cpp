#include <obs.h>
#include <obs-module.h>
#include <QApplication>
#include <QDialog>
#include <QImage>
#include <QLabel>
#include <QTemporaryDir>
#include <QTimer>
#include <cstdio>
#include <memory>

#define CHECK(x) do{if(!(x)){fprintf(stderr,"failed: %s\n",#x);return 1;}}while(false)

int main(int argc,char**argv){
    QApplication app(argc,argv);
    CHECK(argc==3);
    QTemporaryDir scratch;CHECK(scratch.isValid());
    CHECK(obs_startup("en-US",scratch.path().toUtf8().constData(),nullptr));
    obs_video_info vi{};vi.graphics_module="libobs-opengl";vi.fps_num=30;vi.fps_den=1;
    vi.base_width=vi.output_width=128;vi.base_height=vi.output_height=128;
    vi.output_format=VIDEO_FORMAT_RGBA;vi.scale_type=OBS_SCALE_DISABLE;
    CHECK(obs_reset_video(&vi)==OBS_VIDEO_SUCCESS);
    obs_module_t*m=nullptr;
    CHECK(obs_open_module(&m,argv[1],argv[2])==MODULE_SUCCESS&&obs_init_module(m));
    const auto small=scratch.filePath("wrong-size.png");
    const auto full=scratch.filePath("color-source.png");
    QImage wrong(64,32,QImage::Format_RGB888),photo(512,512,QImage::Format_RGB888);
    wrong.fill(Qt::red);photo.fill(Qt::red);
    CHECK(wrong.save(small)&&photo.save(full));
    using Props=std::unique_ptr<obs_properties_t,decltype(&obs_properties_destroy)>;
    auto*cfg=obs_data_create();
    auto create=[&](const QString&file){
        obs_data_set_string(cfg,"mode","colorize");obs_data_set_string(cfg,"source_image",file.toUtf8().constData());
        return obs_source_create_private("lll.sight.jeveration","Preview fixture",cfg);
    };
    auto*source=create(small);CHECK(source);
    {
        Props p(obs_source_properties(source),obs_properties_destroy);
        auto*button=obs_properties_get(p.get(),"preview_input");
        CHECK(button&&obs_property_visible(button)&&obs_property_button_clicked(button,source));
        auto*status=obs_properties_get(p.get(),"setup_status");
        CHECK(status&&QString::fromUtf8(obs_property_description(status)).contains("512x512"));
    }
    obs_source_release(source);obs_wait_for_destroy_queue();
    source=create(full);CHECK(source);
    {
        Props p(obs_source_properties(source),obs_properties_destroy);
        auto*button=obs_properties_get(p.get(),"preview_input");CHECK(button&&obs_property_visible(button));
        auto*status=obs_properties_get(p.get(),"status");
        const QString before=QString::fromUtf8(obs_property_description(status));
        bool pixel_ok=false;
        QTimer::singleShot(0,&app,[&]{
            for(auto*w:QApplication::topLevelWidgets())if(auto*dialog=qobject_cast<QDialog*>(w)){
                if(dialog->objectName()!="sight-jeveration-input-preview")continue;
                if(auto*image=dialog->findChild<QLabel*>("sight-jeveration-input-image")){
                    const auto pixels=image->pixmap().toImage();
                    if(!pixels.isNull()){
                        const auto x=pixels.pixelColor(pixels.width()/2,pixels.height()/2);
                        pixel_ok=x.red()==76&&x.green()==76&&x.blue()==76;
                    }
                }
                dialog->reject();
            }
        });
        CHECK(!obs_property_button_clicked(button,source)&&pixel_ok);
        auto* refresh=obs_properties_get(p.get(),"refresh");
        CHECK(refresh&&obs_property_button_clicked(refresh,source));
        CHECK(QString::fromUtf8(obs_property_description(status))==before);
        auto* unchanged=obs_source_get_settings(source);
        CHECK(QString::fromUtf8(obs_data_get_string(unchanged,"source_image"))==full);
        obs_data_release(unchanged);
        obs_data_set_string(cfg,"mode","text");
        CHECK(obs_property_modified(obs_properties_get(p.get(),"mode"),cfg));
        CHECK(!obs_property_visible(button));
    }
    obs_source_release(source);obs_wait_for_destroy_queue();obs_data_release(cfg);obs_shutdown();
    puts("JEV_INPUT_PREVIEW_PASS=1");
}
