#include "ui/sd-candidate-recovery-dialog.hpp"
#include <QApplication>
#include <QDialog>
#include <QLabel>
#include <QListWidget>
#include <QMessageBox>
#include <QPushButton>
#include <QTemporaryDir>
#include <QTimer>
#include <QThread>
#include <QElapsedTimer>
#include <cassert>
#include <fstream>
#include <memory>
#include <iostream>
#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>

int main(int argc,char**argv){
    QApplication app(argc,argv);
    assert(argc==2);
    QTemporaryDir journal("/tmp/sight-recovery-ui-XXXXXX"),lock("/tmp/sight-recovery-ui-lock-XXXXXX");
    assert(journal.isValid()&&lock.isValid());
    qputenv("SIGHT_SD_CANDIDATE_JOURNAL",journal.path().toUtf8());
    qputenv("LLL_GPU_INIT_LOCK_DIR",lock.path().toUtf8());
    auto pending=(journal.path()+"/sd-dgl-tae-1234.pending").toStdString();
    auto busy=(journal.path()+"/sd-dgl-transition-1235.pending").toStdString();
    auto write_pending=[](const std::string& path){int fd=open(path.c_str(),O_CREAT|O_WRONLY|O_TRUNC,0600);assert(fd>=0);assert(write(fd,"1",1)==1);close(fd);};
    write_pending(pending);write_pending(busy);
    int fd=open(busy.c_str(),O_RDWR);assert(fd>=0&&flock(fd,LOCK_EX|LOCK_NB)==0);
    std::unique_ptr<QDialog> dialog(sight_create_sd_candidate_recovery_dialog(QString::fromLocal8Bit(argv[1])));
    dialog->show();
    auto* list=dialog->findChild<QListWidget*>("sdRecoveryMarkers");
    auto* ack=dialog->findChild<QPushButton*>("sdRecoveryAcknowledge");
    auto* refresh=dialog->findChild<QPushButton*>("sdRecoveryRefresh");
    auto* status=dialog->findChild<QLabel*>("sdRecoveryStatus");
    if(!list||!ack||!refresh||!status){for(auto* child:dialog->findChildren<QObject*>())std::cerr<<child->metaObject()->className()<<" "<<child->objectName().toStdString()<<"\n";}
    assert(list&&ack&&refresh&&status);
    auto until=[&](auto predicate){
        QElapsedTimer elapsed;elapsed.start();
        while(!predicate()&&elapsed.elapsed()<6000){app.processEvents();QThread::msleep(5);}
        assert(predicate());
    };
    until([&]{return list->count()==2&&refresh->isEnabled();});
    int pending_row=-1,busy_row=-1;
    for(int i=0;i<list->count();++i){
        if(list->item(i)->text().startsWith("pending"))pending_row=i;
        if(list->item(i)->text().startsWith("busy"))busy_row=i;
    }
    assert(pending_row>=0&&busy_row>=0);
    list->setCurrentRow(busy_row);assert(!ack->isEnabled());
    list->setCurrentRow(pending_row);assert(ack->isEnabled());
    auto answer=[&](QMessageBox::StandardButton button){
        QTimer::singleShot(0,[button]{
            auto* box=qobject_cast<QMessageBox*>(QApplication::activeModalWidget());assert(box);
            box->button(button)->click();
        });
        ack->click();
    };
    answer(QMessageBox::No);
    assert(std::ifstream(pending).peek()=='1');
    answer(QMessageBox::Yes);
    until([&]{return status->text().startsWith("Acknowledged");});
    assert(std::ifstream(pending).peek()==EOF&&std::ifstream(busy).peek()=='1');
    refresh->click();
    until([&]{return list->count()==1&&refresh->isEnabled();});
    list->setCurrentRow(0);assert(!ack->isEnabled());
    close(fd);
    std::cout<<"SD_RECOVERY_DIALOG_PASS=1 pending=1 busy=1 decline=1 confirmed=1 refresh=1\n";
}
