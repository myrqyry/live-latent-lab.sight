#pragma once
#include "object_categories.hpp"
#include "tasks_tracker.hpp"
#include <cmath>

namespace sight {
struct GestureGate {
    float floor=0.f;
    ObjectCategories allowlist;
    bool operator==(const GestureGate&) const=default;
    void apply(HandData& hand) const {
        if (!allowlist.accepts(hand.gesture) ||
            (floor>0.f && (!std::isfinite(hand.gesture_score) || hand.gesture_score<floor)))
            hand.gesture.clear();
    }
};
inline GestureGate make_gesture_gate(int64_t percent,std::string_view allowed) {
    return {float(std::clamp<int64_t>(percent,0,100))/100.f,
            parse_object_categories(allowed.find_first_not_of(" \t")==std::string_view::npos?0:1,allowed)};
}
}
