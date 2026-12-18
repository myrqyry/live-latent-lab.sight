#pragma once

#include <obs.h>
#include <callback/calldata.h>
#include <callback/proc.h>
#include <QHeaderView>
#include <QLabel>
#include <QPushButton>
#include <QTreeWidget>
#include <QVBoxLayout>
#include <cstring>
#include <vector>

namespace sight_model_health {
inline QString field(const calldata_t&data,const char*key)
{
    const char*value=nullptr;
    return calldata_get_string(&data,key,&value)&&value
        ? QString::fromUtf8(value).simplified().left(240) : QString{};
}

struct Row {
    QString source,state,backend,detail;
};

inline Row read(obs_source_t*source)
{
    const char*id=obs_source_get_id(source);
    if(!id || std::strncmp(id,"lll.sight.",10)!=0)return {};
    auto*proc=obs_source_get_proc_handler(source);
    if(!proc)return {};
    calldata_t data{};
    Row row;
    auto label=[&]{
        row.source=QString::fromUtf8(obs_source_get_name(source)).simplified().left(160);
        if(auto*parent=obs_filter_get_parent(source))
            row.source=QString::fromUtf8(obs_source_get_name(parent)).simplified().left(160)
                +QStringLiteral(" → ")+row.source;
    };
    if(proc_handler_call(proc,"sight_model_health_v1",&data) ||
       proc_handler_call(proc,"sight_inference_status_v1",&data)){
        label();
        const auto phase=field(data,"phase");
        const auto health=field(data,"health");
        row.backend=field(data,"backend");
        row.detail=field(data,"model");
        const auto error=field(data,"error");
        if(!error.isEmpty()){
            if(!row.detail.isEmpty())row.detail+=QStringLiteral(" · ");
            row.detail+=error;
        }
        long long age=-1;
        if(calldata_get_int(&data,"age_ms",&age)&&age>=0){
            if(!row.detail.isEmpty())row.detail+=QStringLiteral(" · ");
            row.detail+=QStringLiteral("Last success %1 s ago").arg(age/1000.,0,'f',1);
            const auto rate=calldata_float(&data,"rate");
            if(rate>0)row.detail+=QStringLiteral(" · %1 results/s").arg(rate,0,'f',1);
        }
        if(phase=="off")row.state="Off";
        else if(phase=="unselected")row.state="No model selected";
        else if(phase=="failed")row.state="Failed";
        else if(phase=="loading")row.state="Loading model";
        else if(phase=="idle")row.state="Waiting for input or inactive";
        else if(health=="error")row.state="Last inference failed";
        else if(health=="recent")row.state="Recent result";
        else if(health=="quiet")row.state="No recent result";
        else if(health=="running"||health=="slow")row.state="Inference in progress";
        else if(phase=="loaded")row.state="Loaded, waiting for output";
        else row.state="Status unavailable";
    }else{
        calldata_free(&data);
        calldata_init(&data);
        const bool latent=proc_handler_call(proc,"sight_sd_latent_stats_v1",&data);
        const bool codec=!latent&&proc_handler_call(proc,"sight_mlvc_worker_v1",&data);
        if(latent||codec){
            label();
            const auto pid=calldata_int(&data,"pid");
            const auto frames=calldata_int(&data,"frames");
            const auto failed=calldata_int(&data,"failed");
            row.state=pid>0?"Worker running":"Worker not running";
            if(latent)row.detail=QStringLiteral("%1 outputs, %2 failures since reset").arg(frames).arg(failed);
            const auto settings=obs_source_get_settings(source);
            const char* stream=settings?obs_data_get_string(settings,"stream_name"):nullptr;
            if(stream&&*stream){
                if(!row.detail.isEmpty())row.detail+=QStringLiteral(" · ");
                row.detail+=QStringLiteral("Stream: ")+QString::fromUtf8(stream).simplified().left(120);
            }
            if(settings)obs_data_release(settings);
        }
    }
    calldata_free(&data);
    if(!row.state.isEmpty()&&!obs_source_enabled(source))row.state="Disabled";
    return row;
}

inline void fill(QTreeWidget*view)
{
    std::vector<obs_source_t*> sources;
    obs_enum_all_sources([](void*data,obs_source_t*s){
        const char*id=obs_source_get_id(s);
        if(id&&std::strncmp(id,"lll.sight.",10)==0)
            if(auto*ref=obs_source_get_ref(s))
                static_cast<std::vector<obs_source_t*>*>(data)->push_back(ref);
        return true;
    },&sources);
    // Query only after returning from the OBS global source-list traversal.
    view->clear();
    for(auto*s:sources){
        auto row=read(s);
        if(!row.state.isEmpty()){
            auto*item=new QTreeWidgetItem(view,{row.source,row.state,row.backend,row.detail});
            for(int i=0;i<4;++i)item->setToolTip(i,item->text(i).toHtmlEscaped());
        }
        obs_source_release(s);
    }
    if(!view->topLevelItemCount())
        new QTreeWidgetItem(view,{"No Sight model sources with a status readout"});
    view->sortItems(0,Qt::AscendingOrder);
}

inline void add(QVBoxLayout*layout,QWidget*parent)
{
    auto*note=new QLabel("Read-only snapshot of sources in the current OBS collection. Loaded means a model session exists, not that it is producing frames. Refresh does not start a worker or download anything.",parent);
    note->setWordWrap(true);layout->addWidget(note);
    auto*view=new QTreeWidget(parent);
    view->setObjectName("sight-model-health");
    view->setHeaderLabels({"Source","State","Backend","Details"});
    view->setRootIsDecorated(false);view->setAlternatingRowColors(true);
    view->setMinimumHeight(130);view->setMaximumHeight(260);
    view->header()->setSectionResizeMode(0,QHeaderView::ResizeToContents);
    view->header()->setSectionResizeMode(1,QHeaderView::ResizeToContents);
    view->header()->setSectionResizeMode(2,QHeaderView::ResizeToContents);
    layout->addWidget(view);
    auto*refresh=new QPushButton("Refresh model health",parent);
    refresh->setObjectName("sight-model-health-refresh");
    layout->addWidget(refresh);
    QObject::connect(refresh,&QPushButton::clicked,view,[view]{fill(view);});
    fill(view);
}
}
