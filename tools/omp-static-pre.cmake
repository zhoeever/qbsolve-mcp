# Included via CMAKE_PROJECT_INCLUDE_BEFORE by tools/omp-static.sh.
#
# The standalone OpenMP source tarball references helpers that normally come from
# llvm/cmake/modules, which the tarball does not carry. Rather than download the whole llvm
# tree to satisfy two macros, provide the equivalents here. Both are thin wrappers over
# functionality cmake has had for years:
#   - LLVMCheckCompilerLinkerFlag -> cmake's own CheckLinkerFlag module
#   - ExtendPath                  -> join a possibly-absolute path
#
# Keeping these in one file loaded through CMAKE_MODULE_PATH means the shim is visible and
# auditable in the repo, instead of being a heredoc buried in workflow YAML.

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/omp-static-modules")
