# Replacement for llvm/cmake/modules/LLVMCheckCompilerLinkerFlag.cmake.
# The OpenMP standalone tarball calls this from runtime/cmake/config-ix.cmake but does not
# ship the definition. cmake's CheckLinkerFlag does the same job.
include(CheckLinkerFlag)

macro(llvm_check_compiler_linker_flag lang flag variable)
  check_linker_flag(${lang} "${flag}" ${variable})
endmacro()
