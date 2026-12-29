if(GPU_LANG STREQUAL "SYCL")
  include(ExternalProject)

  if(DEFINED ENV{DEEPKLOX_PACKAGE_DIR} AND NOT "$ENV{DEEPKLOX_PACKAGE_DIR}" STREQUAL "")
    get_filename_component(DEEPKLOX_SOURCE_DIR "$ENV{DEEPKLOX_PACKAGE_DIR}" ABSOLUTE)
    set(DEEPKLOX_PREBUILT TRUE)
  elseif(DEFINED ENV{DEEPKLOX_SRC_DIR} AND NOT "$ENV{DEEPKLOX_SRC_DIR}" STREQUAL "")
    get_filename_component(DEEPKLOX_SOURCE_DIR "$ENV{DEEPKLOX_SRC_DIR}" ABSOLUTE)
  else()
    FetchContent_Declare(deepklox
      GIT_REPOSITORY https://github.com/intel/DeepKLOX.git
      GIT_TAG 08da641d0cebd712942351be81d36cc49cedfb3e
      GIT_SHALLOW FALSE
      GIT_SUBMODULES_RECURSE TRUE)
    FetchContent_GetProperties(deepklox)
    if(NOT deepklox_POPULATED)
      FetchContent_Populate(deepklox)
    endif()
    set(DEEPKLOX_SOURCE_DIR "${deepklox_SOURCE_DIR}")
  endif()

  if(NOT EXISTS "${DEEPKLOX_SOURCE_DIR}/deepklox/__init__.py" OR
     (NOT DEEPKLOX_PREBUILT AND NOT EXISTS "${DEEPKLOX_SOURCE_DIR}/setup.py"))
    message(FATAL_ERROR "DeepKLOX source or package is missing")
  endif()

  set(DEEPKLOX_LIBRARIES "{{ libraries }}")
  set(DEEPKLOX_LINK_LIBRARIES "{{ link_libraries }}")

  if(NOT DEEPKLOX_PREBUILT)
    # setup.py generates the source manifest consumed by DeepKLOX's CMake build.
    ExternalProject_Add(deepklox_build
      SOURCE_DIR "${DEEPKLOX_SOURCE_DIR}"
      DOWNLOAD_COMMAND ""
      CONFIGURE_COMMAND ""
      BUILD_IN_SOURCE TRUE
      BUILD_ALWAYS TRUE
      BUILD_COMMAND ${CMAKE_COMMAND} -E env
        GPU_ARCHS={{ arch }}
        DEEPKLOX_ENABLED_KERNELS={{ kernels }}
        DEEPKLOX_MHA_HEAD_DIMS={{ head_dims }}
        DEEPKLOX_MHA_DTYPES={{ dtypes }}
        DEEPKLOX_MHA_VARLEN={{ varlen }}
        DEEPKLOX_MHA_PAGED={{ paged }}
        DEEPKLOX_MHA_PAGE_SIZES={{ page_sizes }}
        ${Python3_EXECUTABLE} setup.py build_ext --inplace
      INSTALL_COMMAND "")
  endif()
endif()