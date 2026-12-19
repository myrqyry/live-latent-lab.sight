#include "sd-candidate-recovery-dialog.hpp"
#include "engines/sd_candidate_recovery.hpp"
#include <QDialog>
#include <QLabel>
#include <QListWidget>
#include <QMessageBox>
#include <QProcess>
#include <QPushButton>
#include <QTimer>
#include <QVBoxLayout>
#include <QHBoxLayout>

QDialog* sight_create_sd_candidate_recovery_dialog(const QString& worker,QWidget* parent){
    auto* d=new QDialog(parent);
    d->setWindowTitle("Sight · Diffusion runtime recovery");
    d->resize(500,320);
    auto* layout=new QVBoxLayout(d);
    auto* guidance=new QLabel("Disable affected diffusion sources and filters before recovery. Investigate the interruption first. Acknowledgement permits the next request to retry; it does not verify GPU health.",d);
    guidance->setWordWrap(true);layout->addWidget(guidance);
    auto* status=new QLabel("Reading recovery state…",d);
    status->setObjectName("sdRecoveryStatus");status->setWordWrap(true);status->setTextFormat(Qt::PlainText);
    layout->addWidget(status);
    auto* list=new QListWidget(d);list->setObjectName("sdRecoveryMarkers");layout->addWidget(list);
    auto* buttons=new QHBoxLayout;
    auto* refresh=new QPushButton("Refresh",d);refresh->setObjectName("sdRecoveryRefresh");
    auto* ack=new QPushButton("Acknowledge interruption…",d);ack->setObjectName("sdRecoveryAcknowledge");
    auto* close=new QPushButton("Close",d);
    buttons->addWidget(refresh);buttons->addWidget(ack);buttons->addStretch();buttons->addWidget(close);layout->addLayout(buttons);
    auto* process=new QProcess(d);
    auto* timer=new QTimer(d);timer->setSingleShot(true);timer->setInterval(5000);
    auto enabled=[=]{
        const bool idle=process->state()==QProcess::NotRunning;
        refresh->setEnabled(idle);
        ack->setEnabled(idle&&list->currentItem()&&list->currentItem()->data(Qt::UserRole).isValid());
    };
    auto start=[=](QStringList args){
        if(process->state()!=QProcess::NotRunning)return;
        list->clear();ack->setEnabled(false);refresh->setEnabled(false);
        status->setText("Checking local runtime…");
        process->setProgram(worker);process->setArguments(args);process->start();timer->start();
    };
    QObject::connect(close,&QPushButton::clicked,d,&QDialog::reject);
    QObject::connect(list,&QListWidget::currentItemChanged,d,[=]{enabled();});
    QObject::connect(refresh,&QPushButton::clicked,d,[=]{start({"--recovery-status"});});
    QObject::connect(timer,&QTimer::timeout,d,[=]{if(process->state()!=QProcess::NotRunning)process->kill();});
    QObject::connect(process,&QProcess::errorOccurred,d,[=](QProcess::ProcessError e){
        if(e==QProcess::FailedToStart){timer->stop();status->setText("Could not start the configured worker.");enabled();}
    });
    QObject::connect(process,qOverload<int,QProcess::ExitStatus>(&QProcess::finished),d,[=](int code,QProcess::ExitStatus exit){
        timer->stop();
        const auto output=process->readAllStandardOutput();
        const auto error=process->readAllStandardError();
        if(exit!=QProcess::NormalExit||code!=0){
            status->setText(error.isEmpty()?QString("Recovery command failed or timed out."):QString::fromUtf8(error.left(1024)).trimmed());
            enabled();return;
        }
        if(process->arguments().value(0)=="--acknowledge-interruption"){
            status->setText("Acknowledged. Refresh to inspect remaining journals.");
            enabled();return;
        }
        const auto lines=QString::fromUtf8(output).trimmed().split('\n');
        bool valid=!lines.isEmpty()&&lines[0]=="SIGHT_SD_RECOVERY_V1"&&lines.size()<=257;
        for(int i=1;valid&&i<lines.size();++i){
            const auto fields=lines[i].split(' ');
            if(fields.size()!=2||!lll::engines::candidate_marker_name(fields[1].toStdString())||
                (fields[0]!="pending"&&fields[0]!="busy"&&fields[0]!="invalid")){valid=false;break;}
            auto* item=new QListWidgetItem(fields[0]+" · "+fields[1],list);
            if(fields[0]=="pending")item->setData(Qt::UserRole,fields[1]);
        }
        if(!valid){list->clear();status->setText("Unrecognized recovery response.");}
        else status->setText(list->count()?"Select a pending interruption. Busy and invalid journals cannot be acknowledged here.":"No pending or active recovery journals.");
        enabled();
    });
    QObject::connect(ack,&QPushButton::clicked,d,[=]{
        auto* item=list->currentItem();if(!item||!item->data(Qt::UserRole).isValid())return;
        auto marker=item->data(Qt::UserRole).toString();
        if(QMessageBox::warning(d,"Acknowledge interruption",
            "Confirm affected workers are stopped and you have investigated the interruption. Allow the next request to retry?\n\n"+marker,
            QMessageBox::Yes|QMessageBox::No,QMessageBox::No)==QMessageBox::Yes)
            start({"--acknowledge-interruption",marker});
    });
    QTimer::singleShot(0,d,[=]{start({"--recovery-status"});});
    return d;
}
