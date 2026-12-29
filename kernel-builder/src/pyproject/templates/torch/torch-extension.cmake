# Include Metal shader compilation utilities if needed
if(GPU_LANG STREQUAL "METAL")
    include(${CMAKE_CURRENT_LIST_DIR}/cmake/compile-metal.cmake)
endif()

# Define the extension target with unified parameters
define_gpu_extension_target(
  ${OPS_TARGET}
  OUTPUT_NAME ${OPS_NAME}
  DESTINATION ${OPS_NAME}
  LANGUAGE ${GPU_LANG}
  SOURCES ${SRC}
  COMPILE_FLAGS ${GPU_FLAGS}
  USE_SABI 3
  WITH_SOABI)

# Avoid that definitions of template static data members and static local
# variables in inline functions collide. Leads to subtle bugs between kernels
# that happen to have clashes.
check_cxx_compiler_flag("-fno-gnu-unique" CXX_HAS_NO_GNU_UNIQUE)
if(CXX_HAS_NO_GNU_UNIQUE)
  target_compile_options(${OPS_TARGET} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-gnu-unique>)
  target_compile_options(${OPS_TARGET} PRIVATE $<$<COMPILE_LANGUAGE:GPU_LANGUAGE>:-fno-gnu-unique>)
endif()

if(GPU_LANG STREQUAL "SYCL")
    target_link_options(${OPS_TARGET} PRIVATE ${sycl_link_flags})
    if(TARGET deepklox_build)
        add_dependencies(${OPS_TARGET} deepklox_build)
    elseif(NOT DEEPKLOX_PREBUILT)
        target_link_libraries(${OPS_TARGET} PRIVATE dnnl)
    endif()
    if(DEEPKLOX_LINK_LIBRARIES)
        target_link_directories(${OPS_TARGET} PRIVATE "${DEEPKLOX_SOURCE_DIR}/deepklox")
        string(REPLACE "," ";" _deepklox_link_libraries "${DEEPKLOX_LINK_LIBRARIES}")
        foreach(_library IN LISTS _deepklox_link_libraries)
            target_link_libraries(${OPS_TARGET} PRIVATE "-l:${_library}")
        endforeach()
    endif()
    # Drop symbol tables (incl. .tgtsym) not used at runtime; ELF only.
    if(NOT WIN32)
        add_custom_command(TARGET ${OPS_TARGET} POST_BUILD
            COMMAND ${CMAKE_STRIP} --strip-all --remove-section=.tgtsym $<TARGET_FILE:${OPS_TARGET}>
            VERBATIM)
    endif()
endif()

# Compile Metal shaders if any were found
if(GPU_LANG STREQUAL "METAL")
    if(ALL_METAL_SOURCES)
        compile_metal_shaders(${OPS_TARGET} "${ALL_METAL_SOURCES}" "${METAL_INCLUDE_DIRS}")
    endif()
endif()


# Add kernels_install target for huggingface/kernels library layout
add_kernels_install_target(${OPS_TARGET} "{{ python_name }}" "${BUILD_VARIANT_NAME}"
    DATA_EXTENSIONS "{{ data_extensions | join(';') }}"
    GPU_ARCHS "${ALL_GPU_ARCHS}")

# Add local_install target for local development with get_local_kernel()
add_local_install_target(${OPS_TARGET} "{{ python_name }}" "${BUILD_VARIANT_NAME}"
    DATA_EXTENSIONS "{{ data_extensions | join(';') }}"
    GPU_ARCHS "${ALL_GPU_ARCHS}")

if(GPU_LANG STREQUAL "SYCL" AND (TARGET deepklox_build OR DEEPKLOX_PREBUILT))
    install(CODE "
        execute_process(COMMAND \"${CMAKE_COMMAND}\"
            \"-DDEEPKLOX_SOURCE_DIR=${DEEPKLOX_SOURCE_DIR}\"
            \"-DDEEPKLOX_DESTINATION=${CMAKE_INSTALL_PREFIX}/${BUILD_VARIANT_NAME}/deepklox\"
            \"-DDEEPKLOX_LIBRARIES=${DEEPKLOX_LIBRARIES}\"
            \"-DDEEPKLOX_PACKAGE_ID={{ python_name }}\"
            \"-DDEEPKLOX_BINDING_LIBRARY=${CMAKE_INSTALL_PREFIX}/${BUILD_VARIANT_NAME}/$<TARGET_FILE_NAME:${OPS_TARGET}>\"
            -P \"${CMAKE_CURRENT_LIST_DIR}/cmake/package-deepklox.cmake\"
            RESULT_VARIABLE _deepklox_result)
        if(NOT _deepklox_result EQUAL 0)
            message(FATAL_ERROR \"Could not install DeepKLOX package\")
        endif()
    " COMPONENT ${OPS_TARGET})
    if(TARGET deepklox_build)
        add_dependencies(local_install deepklox_build)
    endif()
    add_custom_command(TARGET local_install POST_BUILD
        COMMAND ${CMAKE_COMMAND}
            "-DDEEPKLOX_SOURCE_DIR=${DEEPKLOX_SOURCE_DIR}"
            "-DDEEPKLOX_DESTINATION=${CMAKE_SOURCE_DIR}/build/${BUILD_VARIANT_NAME}/deepklox"
            "-DDEEPKLOX_LIBRARIES=${DEEPKLOX_LIBRARIES}"
            "-DDEEPKLOX_PACKAGE_ID={{ python_name }}"
            "-DDEEPKLOX_BINDING_LIBRARY=${CMAKE_SOURCE_DIR}/build/${BUILD_VARIANT_NAME}/$<TARGET_FILE_NAME:${OPS_TARGET}>"
            -P "${CMAKE_CURRENT_LIST_DIR}/cmake/package-deepklox.cmake")
endif()
