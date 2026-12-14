#pragma once

#include <ct/reflect_macros.hpp>
#include <ct/types/opencv.hpp>

#include <Aquila/detail/export.hpp>

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core/types.hpp>

namespace aq
{

    // Per-frame tracked object handed between pipeline stages
    // (detector -> tracker -> events). Mirrors Frigate's per-frame tracked
    // object: the id is minted by the tracker when a track first reports
    // ("{frame_time}-{6 alnum}") and doubles as the event id.
    //
    // Kept deliberately flat and copyable. The std::string members make the
    // type non-trivially-copyable, so std::vector<TrackedObject> flows
    // through publishers/subscribers without allocator normalization.
    struct AQUILA_EXPORTS TrackedObject
    {
        std::string id;
        std::string label;
        cv::Rect2f box;
        float score = 0.0f;
        bool stationary = false;
        uint32_t position_changes = 0;
    };

    // Event lifecycle transition states, mirroring Frigate's MQTT
    // {type: "new"|"update"|"end"} messages.
    enum EventUpdateState
    {
        kEventNew = 0,
        kEventUpdate = 1,
        kEventEnd = 2
    };

    // One event lifecycle transition with the current event state.
    // EventDatabase upserts lazily from these (Frigate's should_update_db).
    struct AQUILA_EXPORTS EventUpdate
    {
        std::string id;
        int state = kEventNew;
        std::string label;
        float top_score = 0.0f;
        double start_time = 0.0;
        double end_time = 0.0;
        bool false_positive = false;
        bool stationary = false;
        bool significant_change = false;
        std::vector<cv::Point> path;
    };

} // namespace aq

namespace ct
{
    REFLECT_BEGIN(aq::TrackedObject)
        PUBLIC_ACCESS(id)
        PUBLIC_ACCESS(label)
        PUBLIC_ACCESS(box)
        PUBLIC_ACCESS(score)
        PUBLIC_ACCESS(stationary)
        PUBLIC_ACCESS(position_changes)
    REFLECT_END;

    REFLECT_BEGIN(aq::EventUpdate)
        PUBLIC_ACCESS(id)
        PUBLIC_ACCESS(state)
        PUBLIC_ACCESS(label)
        PUBLIC_ACCESS(top_score)
        PUBLIC_ACCESS(start_time)
        PUBLIC_ACCESS(end_time)
        PUBLIC_ACCESS(false_positive)
        PUBLIC_ACCESS(stationary)
        PUBLIC_ACCESS(significant_change)
        PUBLIC_ACCESS(path)
    REFLECT_END;
} // namespace ct
