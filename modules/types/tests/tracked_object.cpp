#include <Aquila/types/TrackedObject.hpp>

#include <ct/reflect/print.hpp>

#include <gtest/gtest.h>

#include <sstream>
#include <string>

TEST(tracked_object, defaults)
{
    aq::TrackedObject obj;
    EXPECT_EQ(obj.id, "");
    EXPECT_EQ(obj.label, "");
    EXPECT_FLOAT_EQ(obj.score, 0.0f);
    EXPECT_FALSE(obj.stationary);
    EXPECT_EQ(obj.position_changes, 0u);

    obj.id = "1734110400.123-abc123";
    obj.label = "person";
    obj.box = cv::Rect2f(10.0f, 20.0f, 100.0f, 200.0f);
    obj.score = 0.9f;
    obj.stationary = true;
    obj.position_changes = 4;

    aq::TrackedObject copy = obj;
    EXPECT_EQ(copy.id, obj.id);
    EXPECT_EQ(copy.label, obj.label);
    EXPECT_FLOAT_EQ(copy.box.x, obj.box.x);
    EXPECT_FLOAT_EQ(copy.box.y, obj.box.y);
    EXPECT_FLOAT_EQ(copy.box.width, obj.box.width);
    EXPECT_FLOAT_EQ(copy.box.height, obj.box.height);
    EXPECT_FLOAT_EQ(copy.score, obj.score);
    EXPECT_EQ(copy.stationary, obj.stationary);
    EXPECT_EQ(copy.position_changes, obj.position_changes);
}

TEST(tracked_object, event_update_defaults)
{
    aq::EventUpdate update;
    EXPECT_EQ(update.id, "");
    EXPECT_EQ(update.state, aq::kEventNew);
    EXPECT_DOUBLE_EQ(update.start_time, 0.0);
    EXPECT_DOUBLE_EQ(update.end_time, 0.0);
    EXPECT_FALSE(update.false_positive);
    EXPECT_FALSE(update.stationary);
    EXPECT_FALSE(update.significant_change);

    update.id = "1734110400.123-abc123";
    update.state = aq::kEventEnd;
    update.top_score = 0.85f;
    update.start_time = 1000.0;
    update.end_time = 1060.0;
    update.path = {cv::Point(1, 2), cv::Point(3, 4)};
    EXPECT_EQ(update.path.size(), 2u);
}

TEST(tracked_object, vector_flow)
{
    std::vector<aq::TrackedObject> tracks;
    tracks.push_back(aq::TrackedObject());
    tracks.back().id = "1";
    tracks.back().label = "car";

    std::vector<aq::EventUpdate> updates(3);
    updates[0].id = "1";
    updates[0].state = aq::kEventEnd;

    EXPECT_EQ(tracks.size(), 1u);
    EXPECT_EQ(updates.size(), 3u);
    EXPECT_EQ(tracks.front().id, "1");
    EXPECT_EQ(updates.front().state, aq::kEventEnd);
}

TEST(tracked_object, reflection)
{
    std::stringstream ss;
    ct::printStructInfo<aq::TrackedObject>(ss);
    EXPECT_NE(ss.str().find("id"), std::string::npos);
    EXPECT_NE(ss.str().find("box"), std::string::npos);
    EXPECT_NE(ss.str().find("stationary"), std::string::npos);

    std::stringstream ss2;
    ct::printStructInfo<aq::EventUpdate>(ss2);
    EXPECT_NE(ss2.str().find("top_score"), std::string::npos);
    EXPECT_NE(ss2.str().find("false_positive"), std::string::npos);
    EXPECT_NE(ss2.str().find("path"), std::string::npos);
}
