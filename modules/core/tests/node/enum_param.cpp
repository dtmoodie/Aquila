// Regression tests for the ENUM_PARAM macro after the params refactor.
// The new ct::Reflect-driven initParam path only registers params that emit
// a getPtr entry; ENUM_PARAM emitted none, so enum params were invisible
// (getParam(name) == nullptr) and their value lists were never populated
// (EnumParam::getValue() threw std::range_error). See objects.hpp for the
// test_enum_node definition.

#include "common.hpp"
#include "objects.hpp"

#include "MetaObject/object/MetaObjectFactory.hpp"

#include <gtest/gtest.h>

using namespace aq;
using namespace aq::nodes;

TEST(enum_param, registered)
{
    auto stream = mo::IAsyncStream::create();
    auto inst = test_enum_node::create();
    ASSERT_NE(inst, nullptr);
    // Pre-fix: the param was never registered with the object.
    auto param = inst->getParam("test_format");
    ASSERT_NE(param, nullptr);
}

TEST(enum_param, initialized)
{
    auto stream = mo::IAsyncStream::create();
    auto inst = test_enum_node::create();
    ASSERT_NE(inst, nullptr);
    // Pre-fix: the INIT reflection never ran setValue(), so the value list
    // was empty and getValue() threw std::range_error.
    ASSERT_NO_THROW(inst->test_format.getValue());
    ASSERT_EQ(inst->test_format.getValue(), test_enum_node::format_a);
    ASSERT_EQ(inst->test_format.getEnum(), std::string("format_a"));
    // The INIT pass applied the plain param default alongside.
    ASSERT_EQ(inst->plain_param, 5);
}

TEST(enum_param, selection)
{
    auto stream = mo::IAsyncStream::create();
    auto inst = test_enum_node::create();
    ASSERT_NE(inst, nullptr);
    inst->test_format.current_selection = 1;
    ASSERT_EQ(inst->test_format.getValue(), test_enum_node::format_b);
    ASSERT_EQ(inst->test_format.getEnum(), std::string("format_b"));
}

TEST(enum_param, process_reads_value)
{
    auto stream = mo::IAsyncStream::create();
    auto inst = test_enum_node::create();
    ASSERT_NE(inst, nullptr);
    // The exact ImageWriter/FaceDatabase failure path: a switch over
    // EnumParam::getValue() inside node processing. Pre-fix this threw
    // std::range_error on every frame and disabled the node.
    ASSERT_NO_THROW(inst->processImpl());
    ASSERT_EQ(inst->selectedExtension(), std::string(".a"));
    inst->test_format.current_selection = 2;
    ASSERT_EQ(inst->selectedExtension(), std::string(".c"));
}
