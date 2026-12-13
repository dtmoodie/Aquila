#pragma once
#include <ct/types/opencv.hpp>

#include "Classification.hpp"
#include <Aquila/detail/export.hpp>
#include <cereal/cereal.hpp>
#include <ct/reflect.hpp>
#include <ct/types/vector.hpp>
#include <spdlog/fmt/ostr.h>

#include <map>
#include <memory>
#include <ostream>
#include <opencv2/core/matx.hpp>
#include <string>
#include <vector>
namespace aq
{
    struct AQUILA_EXPORTS Category
    {
        Category(const std::string& name = "",
                 cv::Vec3b color = cv::Vec3b::all(255),
                 int32_t parent = -1,
                 unsigned int idx = 0);

        Classification operator()() const;

        Classification operator()(double conf) const;

        const std::string& getName() const;

        int32_t parent;
        std::string name;
        unsigned int index;
        cv::Vec3b color;
    };

    bool operator==(const Category& lhs, const Category& rhs);

    struct AQUILA_EXPORTS CategorySet : public std::vector<Category>
    {
        using Ptr = std::shared_ptr<CategorySet>;
        using ConstPtr = std::shared_ptr<const CategorySet>;

        CategorySet()
        {
        }

        template <class InputIt>
        CategorySet(InputIt first, InputIt last)
            : std::vector<Category>(first, last)
        {
        }

        CategorySet(const std::vector<std::string>& cats,
                    const std::map<std::string, cv::Vec3b>& colormap = std::map<std::string, cv::Vec3b>(),
                    const std::vector<int>& tree = std::vector<int>());

        CategorySet(const std::string& cat_file,
                    const std::map<std::string, cv::Vec3b>& colormap = std::map<std::string, cv::Vec3b>(),
                    const std::vector<int>& tree = std::vector<int>());

        const Category& operator()(const std::string& name) const;

        /*void push_back(Category&& cat);
        void push_back(const Category& cat);*/

      private:
        void colorize(const std::map<std::string, cv::Vec3b>& colormap = std::map<std::string, cv::Vec3b>());
        void hierarchy(const std::vector<int>& tree);
        Category& operator()(const std::string& name);
    };
} // namespace aq

namespace fmt
{
    // fmt 9+ (spdlog 1.x) no longer formats types with an ostream
    // operator<< implicitly; opt in. CategorySet is a std::vector<Category>,
    // so the range formatter (fmt/ranges.h) handles it element-wise once
    // Category is formattable.
    template <>
    struct formatter<aq::Category> : ostream_formatter
    {
    };
} // namespace fmt

namespace std
{
    inline ostream& operator<<(ostream& os, const aq::Category& cat)
    {
        return os << cat.name << " (" << cat.index << ")";
    }
} // namespace std

namespace ct
{
    REFLECT_BEGIN(aq::Category)
        PUBLIC_ACCESS(name)
        PUBLIC_ACCESS(color)
        PUBLIC_ACCESS(parent)
        PUBLIC_ACCESS(index)
    REFLECT_END;

    REFLECT_DERIVED(aq::CategorySet, std::vector<aq::Category>)
        /*MEMBER_FUNCTION(getByName,
                        constFunctionCast<const aq::Category&, const std::string&>(&aq::CategorySet::operator()))*/
    REFLECT_END;
} // namespace ct
