#ifndef AQ_TYPES_SHARED_PTR_HPP
#define AQ_TYPES_SHARED_PTR_HPP
#include <MetaObject/logging/logging.hpp>
#include <MetaObject/runtime_reflection/IDynamicVisitor.hpp>
#include <MetaObject/runtime_reflection/StructTraits.hpp>
#include <MetaObject/runtime_reflection/TraitInterface.hpp>
#include <MetaObject/runtime_reflection/visitor_traits/memory.hpp>

#include <ce/shared_ptr.hpp>

// ce::save/ce::load below delegate to cereal's std::shared_ptr support, which
// cereal.hpp does not include on its own (it is not pulled in by ADL for
// std::shared_ptr pointees); include it here so the delegation compiles in
// every TU that uses ce::shared_ptr serialization
#include <cereal/types/memory.hpp>

namespace mo
{
    // Hook called from the ce::shared_ptr traits below so custom pointer
    // types can control how the pointee is created/serialized. The default
    // creates the concrete type directly; EntityComponentSystem.hpp
    // specializes it to load polymorphic components by type.
    template <class T>
    struct PolymorphicSerializationHelper
    {
        template <class Ptr_t>
        static void load(ILoadVisitor&, Ptr_t& ptr)
        {
            ptr = ce::shared_ptr<T>::create();
        }

        template <class Ptr_t>
        static void save(ISaveVisitor&, const Ptr_t&)
        {
        }
    };

    template <class T>
    struct TTraits<ce::shared_ptr<T>, 5> : virtual StructBase<ce::shared_ptr<T>>
    {

        void load(ILoadVisitor& visitor, void* inst, const std::string&, size_t) const override
        {
            size_t id = 0;
            auto val = this->ptr(inst);
            visitor(&id, "id");
            if (id != 0)
            {
                auto ptr = visitor.getPointer<T>(id);
                if (!ptr)
                {
                    PolymorphicSerializationHelper<T>::load(visitor, *val);
                    //*val = ce::shared_ptr<T>::create();
                    visitor(val->get(), "data");
                    visitor.setSerializedPointer(val->get(), id);
                    auto cache_ptr = *val;
                    visitor.pushCach(std::move(cache_ptr), std::string("shared_ptr ") + typeid(T).name(), id);
                }
                else
                {
                    auto cache_ptr =
                        visitor.popCache<std::shared_ptr<T>>(std::string("shared_ptr ") + typeid(T).name(), id);
                    if (cache_ptr)
                    {
                        *val = cache_ptr;
                    }
                }
            }
        }

        void save(ISaveVisitor& visitor, const void* inst, const std::string&, size_t cnt) const override
        {
            MO_ASSERT_EQ(cnt, 1);
            auto val = this->ptr(inst);
            size_t id = 0;
            id = size_t(val->get());
            auto ptr = visitor.getPointer<T>(id);
            visitor(&id, "id");
            if (*val && ptr == nullptr)
            {
                PolymorphicSerializationHelper<T>::save(visitor, *val);
                visitor(val->get(), "data");
            }
        }

        void visit(StaticVisitor& visitor, const std::string&) const override
        {
            visitor.template visit<T>("data");
        }
    };

    template <class T>
    struct TTraits<ce::shared_ptr<const T>, 5> : virtual StructBase<ce::shared_ptr<const T>>
    {

        void load(ILoadVisitor& visitor, void* inst, const std::string&, size_t) const override
        {
            size_t id = 0;
            auto val = this->ptr(inst);
            visitor(&id, "id");
            if (id != 0)
            {
                auto ptr = visitor.getPointer<T>(id);
                if (ptr)
                {
                    auto cache_ptr =
                        visitor.popCache<std::shared_ptr<T>>(std::string("shared_ptr ") + typeid(T).name(), id);
                    if (cache_ptr)
                    {
                        *val = cache_ptr;
                    }
                }
            }
        }

        void save(ISaveVisitor& visitor, const void* inst, const std::string&, size_t cnt) const override
        {
            MO_ASSERT_EQ(cnt, 1);
            auto val = this->ptr(inst);
            size_t id = 0;
            id = size_t(val->get());
            auto ptr = visitor.getPointer<T>(id);
            visitor(&id, "id");
            if (*val && ptr == nullptr)
            {
                PolymorphicSerializationHelper<T>::save(visitor, *val);
                visitor(val->get(), "data");
            }
        }

        void visit(StaticVisitor& visitor, const std::string&) const override
        {
            visitor.template visit<T>("data");
        }
    };
} // namespace mo

namespace cereal
{
    // std::shared_ptr<const T> cannot use cereal's generic shared_ptr
    // (de)serialization: registerSharedPointer/getSharedPointer take
    // shared_ptr<void>, and there is no const T* -> void* conversion.
    // These are more specialized than the non-const overloads, so they
    // are selected for shared_ptr<const T> and delegate to the plain
    // shared_ptr<T> machinery via const_pointer_cast (same pointee).
    template <class Archive, class T>
    void save(Archive& ar, const std::shared_ptr<const T>& val)
    {
        std::shared_ptr<T> ptr = std::const_pointer_cast<T>(val);
        ar(ptr);
    }

    template <class Archive, class T>
    void load(Archive& ar, std::shared_ptr<const T>& val)
    {
        std::shared_ptr<T> ptr;
        ar(ptr);
        val = std::const_pointer_cast<const T>(std::move(ptr));
    }
} // namespace cereal

namespace ce
{
    template <class AR, class T>
    void save(AR& ar, const ce::shared_ptr<T>& val)
    {
        // val is const, so only ce::shared_ptr's const conversion is
        // available (its std::shared_ptr<T> conversion is non-const and
        // copy-on-write)
        std::shared_ptr<const T> ptr = val;
        ar(ptr);
    }

    template <class AR, class T>
    void load(AR& ar, ce::shared_ptr<T>& val)
    {
        std::shared_ptr<T> ptr;
        ar(ptr);
        val = ptr;
    }
} // namespace ce

#endif // AQ_TYPES_SHARED_PTR_HPP
