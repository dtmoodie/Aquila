#pragma once
#include "Aquila/nodes/Node.hpp"

namespace aq
{
    namespace nodes
    {
        // Base class for nodes that perform processing on the device (GPU)
        class AQUILA_EXPORTS GPUNode : public Node
        {
          public:
            MO_DERIVE(GPUNode, Node)
                MO_END;
        };
    } // namespace nodes
} // namespace aq
