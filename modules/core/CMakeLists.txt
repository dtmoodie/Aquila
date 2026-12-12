file(GLOB_RECURSE src "src/*.cpp" "src/*.cu" "src/*.hpp")

aquila_declare_module(NAME core SRC src
    DEPENDS
        metaobject_core
        metaobject_object
        metaobject_serialization
        metaobject_params
        aquila_rcc
        aquila_utilities
        metaobject_metaparams
        ce
)

# need headers from these modules PUBLIC: core's public headers
# (IAlgorithm.hpp/IGraph.hpp) include Aquila/types/SyncedMemory.hpp for
# include ordering, so every consumer of aquila_core needs the types/src
# include path and minitensor's (headers-only) include paths too.
# aquila_types links aquila_core, so this stays headers-only with no link
# dependency in the reverse direction.
# INTERFACE include directories must be wrapped in BUILD_INTERFACE so the
# export/install context does not reference the source tree (same pattern
# as aquila_declare_module)
get_filename_component(AQUILA_MODULES_DIR "${CMAKE_CURRENT_LIST_DIR}" DIRECTORY)
target_include_directories(aquila_core
    PUBLIC
        $<BUILD_INTERFACE:${AQUILA_MODULES_DIR}/types/src>
        $<INSTALL_INTERFACE:include>
)

# SyncedMemory.hpp pulls in <minitensor/Tensor.hpp>; minitensor is a
# headers-only INTERFACE target, so this adds include paths only
target_link_libraries(aquila_core PUBLIC minitensor)

target_include_directories(aquila_core
    PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../utilities/src
)

target_include_directories(aquila_core
    PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../serialization/src
)

IF(WIN32)
set_target_properties(aquila_core
    PROPERTIES
        ARCHIVE_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/Release
        ARCHIVE_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/Debug
        ARCHIVE_OUTPUT_DIRECTORY_RELWITHDEBINFO ${CMAKE_BINARY_DIR}/RelWithDebInfo
)
ENDIF()

RCC_TARGET_CONFIG(aquila_core libraries libraries_deb libraries_rel)


SUBDIRLIST(tests "${CMAKE_CURRENT_LIST_DIR}/tests")
foreach(test ${tests})
    file(GLOB_RECURSE test_hdr "tests/${test}/*.hpp")
    file(GLOB_RECURSE test_srcs "tests/${test}/*.cpp")
    file(GLOB_RECURSE test_knl "tests/${test}/*.cu")
    LIST(LENGTH test_knl num_knl)
    set(test_name test_aq_${test})
    IF(${num_knl} GREATER 0)
        cuda_add_executable(${test_name} ${test_srcs} ${test_knl} ${test_hdr})
    else()
        add_executable(${test_name} ${test_srcs}  ${test_hdr})
    endif()
    TARGET_LINK_LIBRARIES(${test_name} ${MetaObject_LIBRARIES}  aquila_core gtest gtest_main)
    set_target_properties(${test_name} PROPERTIES FOLDER Tests/Aquila)
    # ctest resolves plain test commands relative to this directory's build
    # tree, but the executable is redirected to the build root (see the top
    # level CMakeLists.txt), so reference it by absolute path and run it from
    # the build root (where test data and plugin .so files live).
    add_test(NAME ${test_name} COMMAND ${CMAKE_BINARY_DIR}/${test_name})
    set_tests_properties(${test_name} PROPERTIES WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
    if(MSVC)
      CONFIGURE_FILE("tests/Test.vcxproj.user.in" ${CMAKE_BINARY_DIR}/Aquila/${test}.vcxproj.user @ONLY)
      CONFIGURE_FILE("tests/Test.vcxproj.user.in" ${CMAKE_BINARY_DIR}/${test}.vcxproj.user @ONLY)
    endif()
endforeach()
