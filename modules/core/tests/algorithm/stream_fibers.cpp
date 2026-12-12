// Regression tests for the fiber-based AsyncStream fixes (local working-tree
// patches in MetaObject). These mirror the MetaObject test_mo_core
// async_stream cases, which are not built in the EagleEye parent build
// (BUILD_TESTS=OFF), so the same failure modes are pinned here:
//
//  - pushWork/pushEvent fibers whose FiberProperty is never changed were
//    orphaned (no property_change hook -> never entered a scheduler's work
//    queue); fixed by force-notifying the fresh fiber's property.
//  - stream fibers ran on the ~64 KiB default fiber stack and overflowed in
//    deep call chains; fixed with 8 MiB pooled fixed-size stacks.

#include "MetaObject/core/IAsyncStream.hpp"
#include "MetaObject/core/SystemTable.hpp"

#include <gtest/gtest.h>

namespace
{
    // Consumes ~1 MiB of stack per level without being inlined away.
    __attribute__((noinline)) size_t deep_stack_frame(size_t depth)
    {
        volatile char frame[1024 * 1024];
        frame[0] = static_cast<char>(depth);
        if (depth > 0)
        {
            return deep_stack_frame(depth - 1) + 1;
        }
        return 1;
    }
} // namespace

TEST(stream_fibers, push_work_default_properties)
{
    auto stream = mo::IAsyncStream::create("test_stream_work");
    ASSERT_NE(stream, nullptr);

    bool work_complete = false;
    stream->pushWork([&work_complete]() { work_complete = true; });
    stream->synchronize();
    ASSERT_TRUE(work_complete);
}

TEST(stream_fibers, push_event_default_properties)
{
    auto stream = mo::IAsyncStream::create("test_stream_event");
    ASSERT_NE(stream, nullptr);

    bool event_ran = false;
    stream->pushEvent([&event_ran]() { event_ran = true; }, 0xabcd);
    stream->synchronize();
    ASSERT_TRUE(event_ran);
}

TEST(stream_fibers, work_deep_stack)
{
    auto stream = mo::IAsyncStream::create("test_stream_work_deep");
    ASSERT_NE(stream, nullptr);

    size_t result = 0;
    stream->pushWork([&result]() { result = deep_stack_frame(6); });
    stream->synchronize();
    ASSERT_EQ(result, 7u);
}

TEST(stream_fibers, event_deep_stack)
{
    auto stream = mo::IAsyncStream::create("test_stream_event_deep");
    ASSERT_NE(stream, nullptr);

    size_t result = 0;
    stream->pushEvent([&result]() { result = deep_stack_frame(6); }, 0xef01);
    stream->synchronize();
    ASSERT_EQ(result, 7u);
}
