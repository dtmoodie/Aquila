// Regression tests for the fiber-based mo::cuda::AsyncStream / Event fixes
// (local working-tree patches in MetaObject). Mirrors the MetaObject
// test_mo_cuda async_stream cases, which are not built in the EagleEye
// parent build (BUILD_TESTS=OFF):
//
//  - pushWork fibers whose FiberProperty is never changed were orphaned
//    (no property_change hook -> never entered a scheduler's work queue);
//    fixed by force-notifying the fresh fiber's property.
//  - stream fibers ran on the ~64 KiB default fiber stack; they now get
//    8 MiB pooled fixed-size stacks.
//  - Event::setCallback fibers were force-notified too.
//
// Each test skips itself when the GPU has less than ~1 GiB free (the tests
// need a CUDA context; the box may be shared with another GPU tenant).

#include <MetaObject/cuda/AsyncStream.hpp>
#include <MetaObject/cuda/Event.hpp>
#include <MetaObject/cuda/Stream.hpp>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

namespace
{
    bool enough_gpu_memory()
    {
        size_t free_bytes = 0, total_bytes = 0;
        return 0 == cudaMemGetInfo(&free_bytes, &total_bytes) && free_bytes >= size_t(1024) * 1024 * 1024;
    }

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

TEST(cuda_stream_fibers, push_work_default_properties)
{
    if (!enough_gpu_memory())
    {
        GTEST_SKIP() << "insufficient free GPU memory";
    }

    auto stream = mo::IAsyncStream::create();
    ASSERT_NE(stream, nullptr);

    bool work_complete = false;
    stream->pushWork([&work_complete]() { work_complete = true; });
    stream->synchronize();
    ASSERT_TRUE(work_complete);
}

TEST(cuda_stream_fibers, push_event_deep_stack)
{
    if (!enough_gpu_memory())
    {
        GTEST_SKIP() << "insufficient free GPU memory";
    }

    auto stream = mo::IAsyncStream::create();
    ASSERT_NE(stream, nullptr);

    size_t result = 0;
    stream->pushEvent([&result]() { result = deep_stack_frame(6); }, 0x4242);
    stream->synchronize();
    ASSERT_EQ(result, 7u);
}

TEST(cuda_stream_fibers, event_callback)
{
    if (!enough_gpu_memory())
    {
        GTEST_SKIP() << "insufficient free GPU memory";
    }

    mo::cuda::Stream stream;
    mo::ObjectPool<CUevent_st> event_pool(2);
    mo::cuda::Event ev(&event_pool);

    volatile bool callback_invoked = false;
    ev.setCallback([&callback_invoked]() { callback_invoked = true; });
    ev.record(stream);

    ASSERT_TRUE(ev.synchronize());
    ASSERT_EQ(callback_invoked, true);
}
