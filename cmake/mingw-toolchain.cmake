# Cross build for the Windows target from Linux: Clang with the
# x86_64-w64-mingw32 target and lld, the mingw-w64 sysroot and its GCC
# libstdc++ headers, static winpthreads and C++ runtime so the result is
# one .exe. The same file builds the dependencies (tools/win_deps.sh) and
# the host:
#   cmake -S . -B build-win -G Ninja -DCMAKE_TOOLCHAIN_FILE=cmake/mingw-toolchain.cmake \
#         -DCMAKE_PREFIX_PATH=$PWD/build/win-deps/prefix
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR AMD64)

set(MINGW_TRIPLE x86_64-w64-mingw32)
set(MINGW_SYSROOT /usr/${MINGW_TRIPLE} CACHE PATH "mingw-w64 sysroot")
file(GLOB MINGW_GCC_DIRS /usr/lib/gcc/${MINGW_TRIPLE}/*)
list(GET MINGW_GCC_DIRS 0 MINGW_GCC_DIR)
get_filename_component(MINGW_GCC_VERSION ${MINGW_GCC_DIR} NAME)

set(CMAKE_C_COMPILER clang)
set(CMAKE_CXX_COMPILER clang++)
set(CMAKE_C_COMPILER_TARGET ${MINGW_TRIPLE})
set(CMAKE_CXX_COMPILER_TARGET ${MINGW_TRIPLE})
set(CMAKE_RC_COMPILER llvm-windres)
set(CMAKE_RC_COMPILER_INIT llvm-windres)
set(CMAKE_SYSROOT ${MINGW_SYSROOT})

if(EXISTS "${MINGW_GCC_DIR}/include/c++/ios")
  set(MINGW_CXX_INCLUDE_ROOT "${MINGW_GCC_DIR}/include/c++")
else()
  set(MINGW_CXX_INCLUDE_ROOT "${MINGW_SYSROOT}/include/c++/${MINGW_GCC_VERSION}")
endif()
set(MINGW_CXX_INCLUDES
  "-isystem ${MINGW_CXX_INCLUDE_ROOT} -isystem ${MINGW_CXX_INCLUDE_ROOT}/${MINGW_TRIPLE}")
# -femulated-tls only where the sysroot's libstdc++ was built with emulated
# TLS and its headers declare those thread_locals extern (Ubuntu's mingw-w64 GCC:
# its __emutls_v.* symbols, which code built against its headers must reference
# the same way). Elsewhere (Arch's mingw-w64-gcc, the release container: emulated
# inside the library, reached through functions by its headers) code built
# against it uses native TLS, and the flag only costs:
# every thread_local access becomes a call to __emutls_get_address - 2,857 call
# sites in the release exe, a draw's recording 65-81% longer and 16-30% fewer
# frames a second on an RTX 3070 Ti Laptop (2026-12-19). -DMINGW_EMULATED_TLS=ON
# or OFF decides it by hand.
# The scan is remembered in the environment: CMake reads this file again for
# each of its test compiles, in the same process.
if(DEFINED MINGW_EMULATED_TLS)
  set(MINGW_TLS_EMULATED ${MINGW_EMULATED_TLS})
elseif(DEFINED ENV{BBHOST_MINGW_TLS_SCANNED})
  set(MINGW_TLS_EMULATED $ENV{BBHOST_MINGW_TLS_SCANNED})
else()
  set(MINGW_TLS_EMULATED OFF)
  foreach(lib "${MINGW_GCC_DIR}/libstdc++.a" "${MINGW_SYSROOT}/lib/libstdc++.a")
    if(EXISTS "${lib}")
      file(STRINGS "${lib}" MINGW_EMUTLS_SYMBOL LIMIT_COUNT 1 REGEX "__emutls_v\._Z")
      if(MINGW_EMUTLS_SYMBOL)
        set(MINGW_TLS_EMULATED ON)
      endif()
      break()
    endif()
  endforeach()
  # The library's own __emutls_v symbols are not enough: Arch's GCC 16 keeps
  # them too (std::__once_callable among them), yet its headers reach them
  # through functions (_GLIBCXX_NO_EXTERN_THREAD_LOCAL in bits/os_defines.h),
  # so code built against it names none of them and links with Clang's own TLS.
  # Only headers that declare them extern - Ubuntu 24.04's GCC 13, where
  # std::call_once then fails to link ("undefined symbol: std::__once_callable")
  # - need the flag.
  if(MINGW_TLS_EMULATED)
    set(MINGW_OS_DEFINES "${MINGW_CXX_INCLUDE_ROOT}/${MINGW_TRIPLE}/bits/os_defines.h")
    if(EXISTS "${MINGW_OS_DEFINES}")
      file(STRINGS "${MINGW_OS_DEFINES}" MINGW_TLS_BY_FUNCTION LIMIT_COUNT 1 REGEX "^#define _GLIBCXX_NO_EXTERN_THREAD_LOCAL")
      if(MINGW_TLS_BY_FUNCTION)
        set(MINGW_TLS_EMULATED OFF)
      endif()
    endif()
  endif()
  set(ENV{BBHOST_MINGW_TLS_SCANNED} ${MINGW_TLS_EMULATED})
  message(STATUS "mingw-toolchain: emulated TLS ${MINGW_TLS_EMULATED} (the sysroot's libstdc++; -DMINGW_EMULATED_TLS=ON|OFF decides it)")
endif()
set(MINGW_TLS_FLAG "")
if(MINGW_TLS_EMULATED)
  set(MINGW_TLS_FLAG " -femulated-tls")
endif()
# -Wno-invalid-constexpr: a libstdc++ header artifact under Clang.
set(CMAKE_CXX_FLAGS_INIT "${MINGW_CXX_INCLUDES} -Wno-invalid-constexpr${MINGW_TLS_FLAG}")
set(CMAKE_EXE_LINKER_FLAGS_INIT
  "-fuse-ld=lld -L${MINGW_GCC_DIR} -static -static-libstdc++ -static-libgcc")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-fuse-ld=lld -L${MINGW_GCC_DIR} -static-libstdc++ -static-libgcc")
# Plugins (add_library MODULE) link like shared libraries. The _INIT form
# only seeds a fresh cache, so this is the cache entry itself.
set(CMAKE_MODULE_LINKER_FLAGS "-fuse-ld=lld -L${MINGW_GCC_DIR} -static-libstdc++ -static-libgcc" CACHE STRING "Windows module link flags")

# libstdc++ here is built on winpthreads; every link gets it last. CMake's
# Windows-Clang platform module overrides the _INIT form, so this is the
# cache entry itself (the platform's list plus winpthread).
set(MINGW_STD_LIBS "-lkernel32 -luser32 -lgdi32 -lwinspool -lshell32 -lole32 -loleaut32 -luuid -lcomdlg32 -ladvapi32 -lwinpthread")
set(CMAKE_CXX_STANDARD_LIBRARIES "${MINGW_STD_LIBS}" CACHE STRING "Windows link libraries")
set(CMAKE_C_STANDARD_LIBRARIES "${MINGW_STD_LIBS}" CACHE STRING "Windows link libraries")

# pkg-config must not hand out the Linux host's ffmpeg or curl: only what the
# sysroot and the prefix carry.
set(MINGW_PKG_DIRS "${MINGW_SYSROOT}/lib/pkgconfig")
foreach(p ${CMAKE_PREFIX_PATH})
  set(MINGW_PKG_DIRS "${MINGW_PKG_DIRS}:${p}/lib/pkgconfig")
endforeach()
set(ENV{PKG_CONFIG_LIBDIR} "${MINGW_PKG_DIRS}")
set(ENV{PKG_CONFIG_PATH} "")

# Searches are re-rooted under these, so the dependency prefix must be one.
set(CMAKE_FIND_ROOT_PATH ${MINGW_SYSROOT} ${CMAKE_PREFIX_PATH})
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
