#include "text_ocr.hpp"
#include "sight_text_v1.h"
#include <tesseract/resultiterator.h>
#include <cmath>
#include <filesystem>
#include <string_view>
#include <algorithm>
namespace sight {
bool TextOcr::load(const std::string& path,const std::string& language) {
    api_.reset();
    last_error_.clear();
    if(path.empty()){last_error_="Select the Tesseract model folder";return false;}
    if(language.empty()||language.size()>512){
        last_error_="Enter OCR languages separated by + (e.g. eng+spa)";return false;
    }
    std::vector<std::string> requested;
    std::string_view rest=language;
    for(;;){
        const auto plus=rest.find('+');
        const auto code=rest.substr(0,plus);
        auto letters=code;
        if(letters.starts_with("script/"))letters.remove_prefix(7);
        if(letters.empty()||letters.size()>64||requested.size()>=16||
           !std::all_of(letters.begin(),letters.end(),[](unsigned char c){
               return (c>='A'&&c<='Z')||(c>='a'&&c<='z')||(c>='0'&&c<='9')||c=='_';
           })){
            last_error_="Invalid OCR language list; use installed codes joined by +";return false;
        }
        requested.emplace_back(code);
        if(plus==std::string_view::npos)break;
        rest.remove_prefix(plus+1);
    }
    for(const auto& code:requested){
        std::error_code error;
        if(!std::filesystem::is_regular_file(std::filesystem::path(path)/(code+".traineddata"),error)||error){
            last_error_="Missing OCR language pack: "+code+".traineddata";return false;
        }
    }
    auto next=std::make_unique<tesseract::TessBaseAPI>();
    if(next->Init(path.c_str(),language.c_str(),tesseract::OEM_LSTM_ONLY)!=0){
        last_error_="Unable to initialize selected OCR language packs";return false;
    }
    // Tesseract may return successful initialization of only part of a
    // combination. Do not present partial recognition as the requested mode.
    std::vector<std::string> loaded;
    next->GetLoadedLanguagesAsVector(&loaded);
    for(const auto& code:requested)
        if(std::find(loaded.begin(),loaded.end(),code)==loaded.end()){
            last_error_="Unable to load OCR language pack: "+code+".traineddata";return false;
        }
    api_=std::move(next);
    return true;
}
TextResult TextOcr::recognize(const std::vector<uint8_t>& gray,unsigned w,unsigned h,int mode) {
    TextResult out;
    if(!api_||!w||!h||w>2048||h>2048||gray.size()!=size_t(w)*h)return out;
    if(mode!=3&&mode!=6&&mode!=7&&mode!=11)return out;
    api_->SetPageSegMode(static_cast<tesseract::PageSegMode>(mode));
    api_->SetImage(gray.data(),int(w),int(h),1,int(w));
    api_->SetSourceResolution(150);
    if(api_->Recognize(nullptr)!=0) {api_->Clear();return out;}
    bool overflow=false;
    {
        std::unique_ptr<tesseract::ResultIterator> it(api_->GetIterator());
        if(it)do {
            TextLine line;
            std::unique_ptr<char[]> text(it->GetUTF8Text(tesseract::RIL_TEXTLINE));
            if(!text||!text[0]||!it->BoundingBox(tesseract::RIL_TEXTLINE,&line.x0,&line.y0,&line.x1,&line.y1))continue;
            if(line.x0<0||line.y0<0||line.x1>int(w)||line.y1>int(h)||line.x0>=line.x1||line.y0>=line.y1)continue;
            line.confidence=it->Confidence(tesseract::RIL_TEXTLINE);
            if(!std::isfinite(line.confidence))continue;
            line.text=text.get();
            out.lines.push_back(std::move(line));
            // Bounded work; an over-capacity result is not silently valid.
            if(out.lines.size()>SIGHT_TEXT_MAX_LINES){out.lines.clear();overflow=true;break;}
        } while(it->Next(tesseract::RIL_TEXTLINE));
        // Empty pages are valid, including an empty iterator.
        out.valid=!overflow;
    }
    api_->Clear();
    return out;
}
}
