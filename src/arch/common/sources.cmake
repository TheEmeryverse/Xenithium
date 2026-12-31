# common: code shared by several archs' runtimes.
xenithium_arch_sources(
  HOST   dflash_plan.cpp dspine_head.cpp vision_cpu.cpp
  DEVICE head_cands.cpp vision.cpp vision_cpu_store.cpp image_store.cpp lm_mat.cpp dflash.cpp)
