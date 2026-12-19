#pragma once
#include <QComboBox>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QSaveFile>
#include <functional>

namespace sight_nr_settings {
struct Snapshot {
    bool valid=false,exists=false;
    QByteArray bytes;
    QJsonObject object;
};
inline Snapshot read(const QString& path){
    Snapshot result;
    if(path.isEmpty())return result;
    QFileInfo info(path);
    if(info.isSymLink())return result;
    result.exists=info.exists();
    if(!result.exists){result.valid=true;return result;}
    QFile f(path);
    if(!info.isFile()||!f.open(QIODevice::ReadOnly)||f.size()>1024*1024)return result;
    result.bytes=f.read(1024*1024+1);
    if(result.bytes.size()>1024*1024||f.error()!=QFileDevice::NoError)return result;
    const auto doc=QJsonDocument::fromJson(result.bytes);
    result.valid=doc.isObject();
    if(result.valid)result.object=doc.object();
    return result;
}
class Controls final: public QGroupBox {
    QString path_;
    Snapshot expected_;
    QComboBox* model_;
    QLineEdit *checkpoint_,*ht_;
    QLabel* note_;
    bool dirty_=false;

    static bool local_path(const QString& value){return value.isEmpty()||QDir::isAbsolutePath(value);}
public:
    Controls(const QString& path,QWidget* parent,std::function<void()> dirty)
        :QGroupBox("Neural Rendering",parent),path_(path),expected_(read(path)){
        setObjectName("sight-neural-models");
        auto* form=new QFormLayout(this);
        model_=new QComboBox(this);model_->setObjectName("sight-neural-model-selection");
        model_->addItem("Small31 (default)","small31");model_->addItem("HT71 (experimental)","legacy71");
        if(expected_.object.value("model").toString()=="legacy71")model_->setCurrentIndex(1);
        form->addRow("Model",model_);
        auto picker=[&](const char* name,const char* property,const char* key,bool folder){
            auto* row=new QWidget(this);
            auto* layout=new QHBoxLayout(row);layout->setContentsMargins(0,0,0,0);
            auto* field=new QLineEdit(expected_.object.value(key).toString(),row);field->setObjectName(name);
            auto* choose=new QPushButton("Browse…",row);
            layout->addWidget(field,1);layout->addWidget(choose);
            form->addRow(property,row);
            connect(choose,&QPushButton::clicked,row,[field,folder]{
                auto selected=folder?QFileDialog::getExistingDirectory(field,"Choose the local HT71 model folder",field->text())
                    :QFileDialog::getOpenFileName(field,"Choose the Small31 checkpoint",field->text(),"Model files (*.pt *.pth *.safetensors);;All files (*)");
                if(!selected.isEmpty())field->setText(selected);
            });
            return field;
        };
        checkpoint_=picker("sight-neural-small31","Small31 checkpoint","checkpoint",false);
        ht_=picker("sight-neural-ht71","HT71 model folder","ht_directory",true);
        note_=new QLabel("HT71 runs in eager FP32. Apply, then recreate the filter or restart OBS to use the selection.",this);
        note_->setWordWrap(true);form->addRow(note_);
        const auto changed=[this,dirty](){dirty_=true;dirty();};
        connect(model_,&QComboBox::currentIndexChanged,this,[changed](int){changed();});
        for(auto* field:{checkpoint_,ht_})connect(field,&QLineEdit::textChanged,this,[changed](const QString&){changed();});
        if(!expected_.valid){
            setEnabled(false);
            note_->setText("Neural configuration cannot be read. Existing settings have not been changed.");
        }
    }
    bool save(){
        if(!dirty_)return true;
        const auto model=model_->currentData().toString(), checkpoint=checkpoint_->text().trimmed(),ht=ht_->text().trimmed();
        auto fail=[this](const char* message){note_->setText(message);return false;};
        if(!local_path(checkpoint)||!local_path(ht))return fail("Choose absolute local model paths.");
        if(model=="legacy71"){
            if(ht.isEmpty()||!QFileInfo(QDir(ht).filePath("manifest.json")).isFile())
                return fail("Select the HT71 model folder containing manifest.json.");
            if(!expected_.object.value("worker").toString().isEmpty())
                return fail("HT71 requires Sight's worker. Remove the custom worker from your local configuration first.");
        }
        const auto current=read(path_);
        if(!current.valid||current.exists!=expected_.exists||current.bytes!=expected_.bytes)
            return fail("Neural configuration changed on disk. Reopen settings before saving.");
        auto data=current.object;
        data["model"]=model;data["checkpoint"]=checkpoint;data["ht_directory"]=ht;
        const auto bytes=QJsonDocument(data).toJson();
        if(!QDir().mkpath(QFileInfo(path_).absolutePath()))return fail("Could not create the neural configuration folder.");
        QSaveFile file(path_);file.setDirectWriteFallback(false);
        if(!file.open(QIODevice::WriteOnly)||file.write(bytes)!=bytes.size()||!file.commit())
            return fail("Could not save the neural model settings.");
        expected_={true,true,bytes,data};dirty_=false;
        note_->setText("Neural model selection saved. Recreate the filter or restart OBS to apply it.");
        return true;
    }
};
}
