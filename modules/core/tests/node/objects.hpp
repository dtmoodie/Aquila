#pragma once
#include "common.hpp"

using namespace aq::nodes;

struct test_node : public Node
{
    static std::vector<std::string> getNodeCategory();

    bool processImpl() override;

    MO_DERIVE(test_node, Node)
        MO_SLOT(void, node_slot, int)
        MO_SIGNAL(void, node_signal, int)
        PARAM(int, test_param, 5)
    MO_END;
};

struct test_output_node : public Node
{
    MO_DERIVE(test_output_node, Node)
        SOURCE(int, value, 0)
    MO_END;
    bool processImpl() override;

    int timestamp = 0;
    int process_count = 0;
};

struct test_input_node : public Node
{
    MO_DERIVE(test_input_node, Node)
        INPUT(int, value)
    MO_END;

    bool processImpl() override;
    int process_count = 0;
};

struct test_multi_input_node : public Node
{
    MO_DERIVE(test_multi_input_node, Node)
        INPUT(int, value1)
        INPUT(int, value2)
    MO_END;
    bool processImpl() override;
};

// Regression object for the ENUM_PARAM macro: after the params refactor the
// ct::Reflect-driven initParam path only sees params that emit a getPtr
// entry, and ENUM_PARAM emitted none -- so the enum param was never
// registered and its value list never populated, and
// EnumParam::getValue() (called from processImpl, as in
// aq::nodes::ImageWriter / aqdlib::FaceDatabase) threw std::range_error on
// every frame.
struct test_enum_node : public Node
{
    enum Formats
    {
        format_a = 0,
        format_b,
        format_c
    };

    MO_DERIVE(test_enum_node, Node)
        PARAM(int, plain_param, 5)
        ENUM_PARAM(test_format, format_a, format_b, format_c)
    MO_END;

    bool processImpl() override;

    // Mirrors the ImageWriter crash path: switch on the enum param value.
    std::string selectedExtension() const
    {
        switch ((Formats)test_format.getValue())
        {
        case format_a:
            return ".a";
        case format_b:
            return ".b";
        default:
            return ".c";
        }
    }
};
