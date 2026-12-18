#include "common/preferences.hpp"
#include <obs-module.h>
#include "engines/jeveration_worker.hpp"
#include "engines/jeveration_image_io.hpp"
#include "core/sight_still_map_v1.h"
#include "core/generative_presets.hpp"
#include <random>
#include <mutex>
#include <limits>
#include <charconv>
#ifdef SIGHT_JEVERATION_QT_PREVIEW
#include <QApplication>
#include <QDialog>
#include <QDialogButtonBox>
#include <QLabel>
#include <QPixmap>
#include <QThread>
#include <QVBoxLayout>
#endif

namespace {
using namespace lll::engines::jeveration;
struct Source {
    NativeJobRunner runner;
    GeneratorWorker worker;
    std::mutex settings_mutex;
    std::string directory,prompt,mode="text",conditional_directory,source_image,dense_directory;
    std::string seed="42",export_path;
    bool bundle=false;
    gs_texture_t* texture=nullptr;
    gs_texture_t* photo=nullptr,*map=nullptr;
    uint64_t map_sequence=0,map_attempted=0;
    std::atomic<bool> map_wanted{false};
    uint32_t map_task=0,map_width=0,map_height=0;
    void clear_map(){
        if(photo)gs_texture_destroy(photo);
        if(map)gs_texture_destroy(map);
        photo=map=nullptr;map_task=map_width=map_height=0;
    }
    Source():worker([this](const Job& job,Cancelled cancel,Progress progress){
        return runner(job,std::move(cancel),std::move(progress));
    }){}
};
const char* name(void*){return obs_module_text("Jeveration.Name");}
void defaults(obs_data_t* s){
    obs_data_set_default_string(s,"seed","42");
    obs_data_set_default_string(s,"mode","text");
    obs_data_set_default_string(s,"prompt","a small red cabin beside a turquoise lake, mountains and pine trees, digital illustration");
}
void update(void* opaque,obs_data_t* s){
    auto& d=*static_cast<Source*>(opaque);
    std::lock_guard lock(d.settings_mutex);
    std::string dir=obs_data_get_string(s,"model_directory"),prompt=obs_data_get_string(s,"prompt");
    std::string seed=obs_data_get_string(s,"seed");
    std::string mode=obs_data_get_string(s,"mode"),conditional=obs_data_get_string(s,"conditional_directory"),source=obs_data_get_string(s,"source_image");
    std::string dense=obs_data_get_string(s,"dense_directory");
    bool bundle=obs_data_get_bool(s,"complete_bundle");
    if(bundle!=d.bundle||dir!=d.directory||prompt!=d.prompt||seed!=d.seed||mode!=d.mode||conditional!=d.conditional_directory||source!=d.source_image||dense!=d.dense_directory)d.worker.cancel();
    d.bundle=bundle;
    d.dense_directory=std::move(dense);
    d.mode=std::move(mode);d.conditional_directory=std::move(conditional);d.source_image=std::move(source);
    d.directory=std::move(dir);d.prompt=std::move(prompt);d.seed=seed;
    d.export_path=obs_data_get_string(s,"export_path");
}
void still_map_read(void* opaque,calldata_t* args){
    calldata_set_bool(args,"available",false);
    auto* v=static_cast<sight_still_map_view_v1*>(calldata_ptr(args,"view"));
    if(!v||v->abi_version!=SIGHT_STILL_MAP_ABI_V1||v->struct_size!=sizeof(*v))return;
    v->photo=v->map=nullptr;v->sequence=0;v->task=v->width=v->height=0;
    if(!gs_get_context())return;
    auto& d=*static_cast<Source*>(opaque);
    d.map_wanted=true;
    if(!d.photo||!d.map||!d.map_sequence)return;
    v->photo=d.photo;v->map=d.map;v->sequence=d.map_sequence;
    v->task=d.map_task;v->width=d.map_width;v->height=d.map_height;
    calldata_set_bool(args,"available",true);
}
void tick(void* opaque,float){
    auto& d=*static_cast<Source*>(opaque);
    std::shared_ptr<const DensePublication> pub;
    uint64_t sequence=0;
    if(!d.worker.try_dense_snapshot(pub,sequence))return;
    if(sequence==d.map_sequence&&(!pub||d.photo||!d.map_wanted.load()||d.map_attempted==sequence))return;
    obs_enter_graphics();
    // A new successful generation invalidates the old analysis. Never pair
    // the previous map with a new image, even if GPU allocation fails.
    d.clear_map();d.map_sequence=sequence;
    if(pub&&d.map_wanted.exchange(false)){
        d.map_attempted=sequence; // No per-frame allocation storm after failure.
        const auto& m=pub->map;
        auto* pixels=pub->photo_rgba.data();
        const bool normal=pub->task==DenseTask::normal;
        const auto* values=reinterpret_cast<const uint8_t*>(normal?pub->normal_rgba.data():m.values.data());
        d.photo=gs_texture_create(m.width,m.height,GS_RGBA,1,&pixels,0);
        d.map=gs_texture_create(m.width,m.height,normal?GS_RGBA32F:GS_R32F,1,&values,0);
        if(d.photo&&d.map){
            d.map_task=normal?SIGHT_STILL_MAP_NORMAL:pub->task==DenseTask::depth?SIGHT_STILL_MAP_DEPTH:SIGHT_STILL_MAP_SEG;
            d.map_width=m.width;d.map_height=m.height;
        }else {d.clear_map();blog(LOG_ERROR,"[Sight Jeveration] Still-map upload failed");}
    }
    obs_leave_graphics();
}
void* create(obs_data_t* s,obs_source_t* context){
    try{auto d=std::make_unique<Source>();update(d.get(),s);proc_handler_add(obs_source_get_proc_handler(context),SIGHT_STILL_MAP_DECL_V1,still_map_read,d.get());return d.release();}
    catch(const std::exception& e){blog(LOG_ERROR,"[Sight Jeveration] %s",e.what());return nullptr;}
}
void destroy(void* opaque){
    auto* d=static_cast<Source*>(opaque);
    if(!d)return;
    d->worker.cancel();
    obs_enter_graphics();
    if(d->texture)gs_texture_destroy(d->texture);
    d->clear_map();
    obs_leave_graphics();
    delete d; // worker joins before engine is destroyed
}
bool refresh(obs_properties_t* props,obs_property_t*,void* opaque){
    if(!opaque)return false;
    auto& d=*static_cast<Source*>(opaque);
    obs_property_set_description(obs_properties_get(props,"status"),d.worker.status().c_str());

    return true;
}
constexpr const char* setup_unchecked="Selected files not yet checked. This is separate from worker status.";
bool clear_setup_check(obs_properties_t* props,obs_property_t*,obs_data_t*){
    auto*label=obs_properties_get(props,"setup_status");
    if(!label)return false;
    obs_property_set_description(label,setup_unchecked);
    obs_property_text_set_info_type(label,OBS_TEXT_INFO_NORMAL);
    return true;
}
bool check_setup(obs_properties_t* props,obs_property_t*,void* opaque){
    auto*label=obs_properties_get(props,"setup_status");
    if(!opaque||!label)return false;
    auto&d=*static_cast<Source*>(opaque);
    std::string mode,base,conditional,dense,image;
    bool bundle=false;
    {
        std::lock_guard lock(d.settings_mutex);
        mode=d.mode;base=d.directory;conditional=d.conditional_directory;
        dense=d.dense_directory;image=d.source_image;bundle=d.bundle;
    }
    std::string issue;
    try {
        const auto use=dense_task_for_mode(mode)?SetupMode::dense:task_for_mode(mode)?SetupMode::conditional:SetupMode::text;
        if(base.empty())issue="Choose the base model folder";
        else if(use==SetupMode::conditional&&!bundle&&conditional.empty())issue="Choose the conditional model folder";
        else if(use==SetupMode::dense&&!bundle&&dense.empty())issue="Choose the dense analysis folder";
        else if(use==SetupMode::text&&mode!="text")issue="Unsupported mode";
        else issue=model_files_issue(base,resolve_model_roots(base,conditional,dense,bundle),use);
        if(issue.empty()&&use!=SetupMode::text){
            std::error_code ec;
            if(image.empty()||!std::filesystem::is_regular_file(std::filesystem::u8path(image),ec))
                issue="Choose a local source image";
        }
    }catch(const std::exception&){issue="Could not inspect the selected local files";}
    const auto text=issue.empty()?
        "Required files match the pinned sizes. The worker still checks digests, input image and CUDA compatibility when started.":
        "Setup check: "+issue+".";
    obs_property_set_description(label,text.c_str());
    obs_property_text_set_info_type(label,issue.empty()?OBS_TEXT_INFO_NORMAL:OBS_TEXT_INFO_WARNING);
    return true;
}
#ifdef SIGHT_JEVERATION_QT_PREVIEW
bool has_preview_ui(){
    return qobject_cast<QApplication*>(QCoreApplication::instance())!=nullptr;
}
bool preview_input(obs_properties_t* props,obs_property_t*,void* opaque){
    auto* app=qobject_cast<QApplication*>(QCoreApplication::instance());
    if(!opaque||!app||QThread::currentThread()!=app->thread())return false;
    auto&d=*static_cast<Source*>(opaque);
    std::string mode,path;
    {
        std::lock_guard lock(d.settings_mutex);
        mode=d.mode;path=d.source_image;
    }
    const auto task=task_for_mode(mode);
    const bool dense=dense_task_for_mode(mode).has_value();
    if(!task&&!dense)return false;
    try{
        if(path.empty())throw std::runtime_error("Choose a local source image first");
        // The same size/encoding and colorization rules as actual inference.
        // No job, model weights, GPU context or file write is involved.
        SourceRgb rgb;
        if(dense)rgb=read_dense_rgb(std::filesystem::u8path(path));
        else rgb={condition_source_rgb(*task,read_source_rgb(std::filesystem::u8path(path))),512,512};
        const QImage input(rgb.pixels.data(),rgb.width,rgb.height,rgb.width*3,QImage::Format_RGB888);
        QDialog dialog(QApplication::activeWindow());
        dialog.setObjectName("sight-jeveration-input-preview");
        dialog.setWindowTitle("Jeveration input preview");
        auto*layout=new QVBoxLayout(&dialog);
        const char* guidance=dense?"Dense analysis keeps the source aspect and map dimensions.":*task==EditTask::edge?
            "Use a light edge map on black. This mode does not detect edges.":*task==EditTask::depth?
            "Use a prepared depth map, bright for near and dark for far. This mode does not estimate depth.":
            *task==EditTask::colorize?"The model receives this grayscale input.":"The model receives these RGB pixels.";
        auto* text=new QLabel(QStringLiteral("%1 × %2. %3").arg(rgb.width).arg(rgb.height).arg(QString::fromUtf8(guidance)),&dialog);
        text->setTextFormat(Qt::PlainText);text->setWordWrap(true);text->setMaximumWidth(512);layout->addWidget(text);
        auto* preview=new QLabel(&dialog);
        preview->setObjectName("sight-jeveration-input-image");
        preview->setPixmap(QPixmap::fromImage(input.scaled(512,440,Qt::KeepAspectRatio,Qt::SmoothTransformation)));
        preview->setAlignment(Qt::AlignCenter);layout->addWidget(preview);
        auto* buttons=new QDialogButtonBox(QDialogButtonBox::Close,&dialog);
        QObject::connect(buttons,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);layout->addWidget(buttons);
        dialog.exec();
        return false;
    }catch(const std::exception&e){
        auto*label=obs_properties_get(props,"setup_status");
        const auto message=std::string("Input preview: ")+e.what()+".";
        obs_property_set_description(label,message.c_str());
        obs_property_text_set_info_type(label,OBS_TEXT_INFO_WARNING);
        return true;
    }
}
#endif
bool generate(obs_properties_t* props,obs_property_t* p,void* opaque){
    if(!opaque)return false;
    auto& d=*static_cast<Source*>(opaque);
    try{
        std::lock_guard lock(d.settings_mutex);
        const auto roots=resolve_model_roots(d.directory,d.conditional_directory,d.dense_directory,d.bundle);
        if(auto task=dense_task_for_mode(d.mode)){
            if((!d.bundle&&d.dense_directory.empty())||d.source_image.empty()||d.directory.empty()){
                obs_property_set_description(obs_properties_get(props,"status"),"Choose the base model, dense model directory and source image");return true;
            }
            Job job{d.directory,"",42};
            job.dense=DenseRequest{roots.dense,{},0,0,*task};
            job.source_file=d.source_image;
            d.worker.submit(std::move(job));
            return refresh(props,p,opaque);
        }
        int64_t parsed=0;auto [end,err]=std::from_chars(d.seed.data(),d.seed.data()+d.seed.size(),parsed);
        if(err!=std::errc{}||end!=d.seed.data()+d.seed.size()||parsed < -1 || parsed > int64_t(std::numeric_limits<uint32_t>::max())){
            obs_property_set_description(obs_properties_get(props,"status"),"Seed outside uint32 range");return true;
        }
        const auto seed=parsed<0?uint32_t(std::random_device{}()):uint32_t(parsed);
        Job job{d.directory,d.prompt,seed};
        if(auto task=task_for_mode(d.mode)){
            if((!d.bundle&&d.conditional_directory.empty())||d.source_image.empty()||d.directory.empty()){
                obs_property_set_description(obs_properties_get(props,"status"),"Choose a conditional model directory and 512x512 source image");return true;
            }
            auto texts=edit_texts(*task,d.prompt);
            job.edit=EditRequest{roots.edit,{},std::move(texts.instruction),std::move(texts.decoder_text),*task};
            if(*task==EditTask::colorize)job.prompt=job.edit->instruction;
            job.source_file=d.source_image;
        }else if(d.mode!="text"){
            obs_property_set_description(obs_properties_get(props,"status"),"Unsupported generation mode");return true;
        }
        if(!d.worker.submit(std::move(job))&&!d.worker.busy()){
            obs_property_set_description(obs_properties_get(props,"status"),"Choose a model directory and a nonempty prompt (max 8192 UTF-8 bytes)");return true;
        }
    }catch(const std::exception& e){obs_property_set_description(obs_properties_get(props,"status"),e.what());return true;}
    return refresh(props,p,opaque);
}
bool export_map(obs_properties_t* props,obs_property_t* p,void* opaque){
    if(!opaque)return false;
    auto& d=*static_cast<Source*>(opaque);
    try{
        std::lock_guard lock(d.settings_mutex);
        if(!d.worker.submit_export(std::filesystem::u8path(d.export_path))){
            obs_property_set_description(obs_properties_get(props,"status"),"Choose an unused .npy filename and complete an analysis first; no other job may be running");
            return true;
        }
    }catch(const std::exception& e){obs_property_set_description(obs_properties_get(props,"status"),e.what());return true;}
    return refresh(props,p,opaque);
}
bool cancel(obs_properties_t* props,obs_property_t* p,void* opaque){
    if(!opaque)return false;
    static_cast<Source*>(opaque)->worker.cancel();
    return refresh(props,p,opaque);
}
void edit_visibility(obs_properties_t* p,std::string_view mode,bool bundle){
    const auto task=task_for_mode(mode);
    const bool dense=dense_task_for_mode(mode).has_value();
    auto* preset=obs_properties_get(p,"prompt_preset");
    sight::generative::fill_prompts(preset,mode);
    obs_property_set_visible(preset,!dense&&task!=EditTask::colorize);
    sight::generative::tip(p,"prompt",task==EditTask::style?"Describe the transformation while identifying what should stay unchanged. Presets fill this editable field.":task.has_value()?"Describe the desired image; the prepared conditioning map supplies the spatial structure.":"Describe subjects, composition, lighting and style. More words do not necessarily improve results.");
    sight::generative::tip(p,"source_image",dense?"Choose a still photo up to 2048 pixels per side. The analysis map preserves original dimensions; model detail is coarser.":task==EditTask::edge?"Choose an existing white-on-black soft-edge map, exactly 512 × 512. This mode does not detect edges.":task==EditTask::depth?"Choose an existing bright-near depth map, exactly 512 × 512. This mode does not estimate depth.":"Choose an exact 512 × 512 PNG/JPEG. Colorization converts the image to grayscale.");
    obs_property_set_visible(obs_properties_get(p,"conditional_directory"),!bundle&&task.has_value());
    obs_property_set_visible(obs_properties_get(p,"dense_directory"),!bundle&&dense);
    obs_property_set_description(obs_properties_get(p,"model_directory"),obs_module_text(bundle?"Jeveration.BundleDirectory":"Jeveration.Directory"));
    auto* image=obs_properties_get(p,"source_image");
    auto* prompt=obs_properties_get(p,"prompt");
    obs_property_set_visible(image,dense||task.has_value());
#ifdef SIGHT_JEVERATION_QT_PREVIEW
    if(auto*preview=obs_properties_get(p,"preview_input"))
        obs_property_set_visible(preview,dense||task.has_value());
#endif
    obs_property_set_visible(prompt,!dense&&task!=EditTask::colorize);
    obs_property_set_visible(obs_properties_get(p,"seed"),!dense);
    obs_property_set_description(obs_properties_get(p,"generate"),obs_module_text(dense?"Jeveration.Analyze":"Jeveration.Generate"));
    obs_property_set_description(obs_properties_get(p,"capability"),obs_module_text(dense?"Jeveration.DenseCapability":"Jeveration.Capability"));
    const char* source_label="Jeveration.SourceImage";
    const char* prompt_label="Jeveration.Prompt";
    if(task==EditTask::edge){source_label="Jeveration.EdgeMap";prompt_label="Jeveration.Caption";}
    if(task==EditTask::depth){source_label="Jeveration.DepthMap";prompt_label="Jeveration.Caption";}
    if(task==EditTask::colorize)source_label="Jeveration.ColorizePhoto";
    if(dense)source_label="Jeveration.AnalysisImage";
    if(task==EditTask::style)prompt_label="Jeveration.StyleInstruction";
    obs_property_set_description(image,obs_module_text(source_label));
    obs_property_set_description(prompt,obs_module_text(prompt_label));
}
bool mode_changed(obs_properties_t* p,obs_property_t*,obs_data_t* settings){
    obs_data_set_string(settings,"prompt_preset","");
    edit_visibility(p,obs_data_get_string(settings,"mode"),obs_data_get_bool(settings,"complete_bundle"));
    return clear_setup_check(p,nullptr,settings);
}
obs_properties_t* properties(void* opaque){
    auto* p=obs_properties_create();
    auto* mode=obs_properties_add_list(p,"mode",obs_module_text("Jeveration.Mode"),OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_STRING);
    obs_property_list_add_string(mode,obs_module_text("Jeveration.TextToImage"),"text");
    obs_property_list_add_string(mode,obs_module_text("Jeveration.StyleTransfer"),"style");
    obs_property_list_add_string(mode,obs_module_text("Jeveration.EdgeToImage"),"hed");
    obs_property_list_add_string(mode,obs_module_text("Jeveration.DepthToImage"),"depth");
    obs_property_list_add_string(mode,obs_module_text("Jeveration.Colorization"),"colorize");
    obs_property_list_add_string(mode,obs_module_text("Jeveration.AnalysisSeg"),"analyze_seg");
    obs_property_list_add_string(mode,obs_module_text("Jeveration.AnalysisDepth"),"analyze_depth");
    obs_property_list_add_string(mode,obs_module_text("Jeveration.AnalysisNormals"),"analyze_normal");
    obs_property_set_modified_callback(mode,mode_changed);
    auto* bundle=obs_properties_add_bool(p,"complete_bundle",obs_module_text("Jeveration.UseBundle"));
    obs_property_set_modified_callback(bundle,mode_changed);
    obs_properties_add_path(p,"model_directory",obs_module_text("Jeveration.Directory"),OBS_PATH_DIRECTORY,nullptr,sight_preferences::directory().c_str());
    obs_properties_add_path(p,"conditional_directory",obs_module_text("Jeveration.ConditionalDirectory"),OBS_PATH_DIRECTORY,nullptr,sight_preferences::directory().c_str());
    obs_properties_add_path(p,"dense_directory",obs_module_text("Jeveration.DenseDirectory"),OBS_PATH_DIRECTORY,nullptr,sight_preferences::directory().c_str());
    obs_properties_add_path(p,"source_image",obs_module_text("Jeveration.SourceImage"),OBS_PATH_FILE,"Images (*.png *.jpg *.jpeg)",nullptr);
#ifdef SIGHT_JEVERATION_QT_PREVIEW
    if(has_preview_ui())obs_properties_add_button2(p,"preview_input","Preview source image…",preview_input,nullptr);
#endif
    auto* preset=obs_properties_add_list(p,"prompt_preset","Apply prompt preset",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_STRING);
    obs_property_set_modified_callback(preset,sight::generative::apply_prompt);
    obs_properties_add_text(p,"prompt",obs_module_text("Jeveration.Prompt"),OBS_TEXT_MULTILINE);
    obs_properties_add_text(p,"seed",obs_module_text("Jeveration.Seed"),OBS_TEXT_DEFAULT);
    obs_properties_add_text(p,"capability",obs_module_text("Jeveration.Capability"),OBS_TEXT_INFO);
    auto* setup=obs_properties_add_text(p,"setup_status",setup_unchecked,OBS_TEXT_INFO);
    obs_property_text_set_info_word_wrap(setup,true);
    obs_properties_add_button2(p,"check_setup","Check selected files",check_setup,nullptr);
    for(const char* key:{"model_directory","conditional_directory","dense_directory","source_image"})
        obs_property_set_modified_callback(obs_properties_get(p,key),clear_setup_check);
    obs_properties_add_text(p,"status","Ready",OBS_TEXT_INFO);
    obs_properties_add_button2(p,"generate",obs_module_text("Jeveration.Generate"),generate,nullptr);
    obs_properties_add_button2(p,"cancel",obs_module_text("Jeveration.Cancel"),cancel,nullptr);
    obs_properties_add_path(p,"export_path",obs_module_text("Jeveration.ExportPath"),OBS_PATH_FILE_SAVE,"NumPy array (*.npy)",nullptr);
    obs_properties_add_button2(p,"export_map",obs_module_text("Jeveration.ExportMap"),export_map,nullptr);
    obs_properties_add_text(p,"export_info",obs_module_text("Jeveration.ExportInfo"),OBS_TEXT_INFO);
    obs_properties_add_button2(p,"refresh",obs_module_text("Jeveration.Refresh"),refresh,nullptr);
    std::string selected="text";bool bundled=false;
    if(opaque){
        auto& d=*static_cast<Source*>(opaque);
        {std::lock_guard lock(d.settings_mutex);selected=d.mode;bundled=d.bundle;}
        refresh(p,nullptr,opaque);
    }
    using sight::generative::tip;
    tip(p,"mode","Choose a generation or still-image analysis task. Changing modes does not start inference.");
    tip(p,"complete_bundle","Use one previously qualified local folder for all eight modes. Off keeps the separate legacy directory selectors.");
    tip(p,"model_directory","Select the pinned local assets or complete bundle. Required files are integrity-checked during inference; no automatic download.");
    tip(p,"conditional_directory","Choose the qualified backbone, vision and source decoder folder for editing, edge/depth conditioning and colorization.");
    tip(p,"dense_directory","Choose the qualified dense backbone, vision and learned head folder for segmentation, depth or normals.");
    tip(p,"prompt_preset","Replace only the editable prompt with a task-specific example. Does not change your source, seed, model or start generation.");
    tip(p,"seed","Repeat a seed and unchanged inputs for reproducible output on the same runtime. -1 chooses a random seed.");
    tip(p,"generate","Start one local job. Generation is 512 × 512; scene analysis is on demand. Existing results remain visible until a new job succeeds.");
    tip(p,"cancel","Request cancellation at a graph boundary or during map export. Last successful output is kept.");
    tip(p,"export_path","Choose a new .npy destination. Existing files are never replaced; the filesystem must support hard links.");
    tip(p,"export_map","Save the original-size numerical map from the last completed analysis, without new inference or GPU readback.");
    tip(p,"check_setup","Check the applied local paths and file sizes for this mode, without loading weights, downloading, or starting inference.");
    tip(p,"refresh","Refresh the worker status and last generation seed without starting another job.");
    edit_visibility(p,selected,bundled);
    return p;
}
uint32_t dimension(void*){return 512;}
void render(void* opaque,gs_effect_t*){
    auto& d=*static_cast<Source*>(opaque);
    auto rgba=d.worker.take_image();
    if(!rgba.empty()){
        const uint8_t* pixels=rgba.data();
        auto* next=gs_texture_create(512,512,GS_RGBA,1,&pixels,0);
        if(next){if(d.texture)gs_texture_destroy(d.texture);d.texture=next;}
        else blog(LOG_ERROR,"[Sight Jeveration] Texture upload failed; retaining previous image");
    }
    if(!d.texture)return;
    if(auto* active=gs_get_effect()){
        if(auto* image=gs_effect_get_param_by_name(active,"image")){
            gs_effect_set_texture(image,d.texture);
            gs_draw_sprite(d.texture,0,512,512);
        }
        return;
    }
    auto* base=obs_get_base_effect(OBS_EFFECT_DEFAULT);
    if(!base)return;
    gs_effect_set_texture(gs_effect_get_param_by_name(base,"image"),d.texture);
    while(gs_effect_loop(base,"Draw"))gs_draw_sprite(d.texture,0,512,512);
}
}
obs_source_info jeveration_source_info={
    .id="lll.sight.jeveration",
    .type=OBS_SOURCE_TYPE_INPUT,
    .output_flags=OBS_SOURCE_VIDEO | OBS_SOURCE_CUSTOM_DRAW,
    .get_name=name,
    .create=create,
    .destroy=destroy,
    .get_width=dimension,
    .get_height=dimension,
    .get_defaults=defaults,
    .get_properties=properties,
    .update=update,
    .video_tick=tick,
    .video_render=render,
};
