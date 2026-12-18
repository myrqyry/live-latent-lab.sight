// SPDX-License-Identifier: Apache-2.0
// Model/operator selection derived from TensorFlow Authors' person_detection example (2022).
#pragma once
#include <array>
#include <cstdint>
#include <algorithm>
#include <optional>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/models/person_detect_model_data.h"

namespace sight::micro {
struct PresenceScores { int person_raw=0, no_person_raw=0; };
class PersonPresence {
    alignas(16) std::array<uint8_t,136*1024> arena_{};
    tflite::MicroMutableOpResolver<5> ops_;
    std::optional<tflite::MicroInterpreter> interpreter_;
    bool attempted_=false, ready_=false;
public:
    PersonPresence()=default;
    PersonPresence(const PersonPresence&)=delete;
    PersonPresence& operator=(const PersonPresence&)=delete;
    // Worker-owned; inputs are already model-domain INT8 96x96 grayscale.
    bool initialize() {
        if(attempted_)return ready_;
        attempted_=true;
        const auto* model=tflite::GetModel(g_person_detect_model_data);
        if(model->version()!=TFLITE_SCHEMA_VERSION ||
            ops_.AddAveragePool2D(tflite::Register_AVERAGE_POOL_2D_INT8())!=kTfLiteOk ||
            ops_.AddConv2D(tflite::Register_CONV_2D_INT8())!=kTfLiteOk ||
            ops_.AddDepthwiseConv2D(tflite::Register_DEPTHWISE_CONV_2D_INT8())!=kTfLiteOk ||
            ops_.AddReshape()!=kTfLiteOk ||
            ops_.AddSoftmax(tflite::Register_SOFTMAX_INT8())!=kTfLiteOk)return false;
        interpreter_.emplace(model,ops_,arena_.data(),arena_.size());
        if(interpreter_->AllocateTensors()!=kTfLiteOk)return false;
        auto* in=interpreter_->input(0);auto* out=interpreter_->output(0);
        ready_=in&&out&&in->type==kTfLiteInt8&&in->bytes==9216&&
            out->type==kTfLiteInt8&&out->bytes==2;
        return ready_;
    }
    bool classify(const int8_t* image,size_t n,PresenceScores& result) {
        result={};
        if(!ready_||!image||n!=9216)return false;
        std::copy_n(image,n,interpreter_->input(0)->data.int8);
        if(interpreter_->Invoke()!=kTfLiteOk){ready_=false;return false;}
        const auto* values=interpreter_->output(0)->data.int8;
        result={values[1],values[0]};return true;
    }
    size_t arena_used_bytes()const {return ready_?interpreter_->arena_used_bytes():0;}
};
}
