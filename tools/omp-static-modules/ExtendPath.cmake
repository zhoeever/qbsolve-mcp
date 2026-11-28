# Replacement for llvm/cmake/modules/ExtendPath.cmake.
# Used by runtime/src/CMakeLists.txt only to resolve the install directory for the
# libgomp/libiomp5 compatibility symlinks; libomp.a does not depend on it.
macro(extend_path variable)
  set(new_path)
  foreach(path ${ARGN})
    if(IS_ABSOLUTE "${path}")
      set(new_path "${path}")
    else()
      set(new_path "${new_path}/${path}")
    endif()
  endforeach()
  set(${variable} "${new_path}")
endmacro()
