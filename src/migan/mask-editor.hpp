#pragma once
#include "core/ocr_editor_geometry.hpp"
#include "migan/painted-mask.hpp"
#include <QImage>
#include <functional>
#include <optional>

namespace sight::migan {
struct MaskPreview {
    QImage image;
    unsigned width=0, height=0;
};
using MaskRequest=std::function<void()>;
using MaskRead=std::function<std::optional<MaskPreview>()>;
// Return the square context crop in source pixels for an eligible mask.
using MaskContext=std::function<std::optional<QRect>(OcrEditorRect)>;
std::optional<OcrEditorRect> edit_mask(OcrEditorRect initial, unsigned width,
    unsigned height, MaskRequest request, MaskRead read, MaskContext context);
using PaintedContext=std::function<std::optional<QRect>(MaskBounds)>;
std::optional<PaintedMask> paint_mask(PaintedMask initial, unsigned width,
    unsigned height, MaskRequest request, MaskRead read, PaintedContext context);
}
